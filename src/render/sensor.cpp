#include "parallel.hpp"
#include "sky.hpp"

#include <span>
#include <stdexcept>

namespace sierra {
namespace {
using render::Light, render::pan, render::parallel_for;

// Three box passes per axis approximate a Gaussian with variance r(r+1).
// A running sum keeps cost independent of ground radius even at 30 cm GSD.
// Reflect at the image edge to preserve both flat fields and total flux.
void adjacency(std::vector<Light>& image, int w, int h, Light fraction, float sigma) {
    if (fraction.peak()<=0 || sigma<0.5f) return;
    std::vector<Light> blurred(image), temp(image.size());
    for (int axis=0; axis<2; ++axis) {
        int extent = axis ? h : w, stride = axis ? w : 1;
        int radius = int(std::min(float(extent-1),std::round(std::hypot(sigma,0.5f)-0.5f)));
        if (radius==0) continue;
        float norm = 1.f/(2*radius+1);
        for (int pass=0; pass<3; ++pass) {
            parallel_for(axis ? w : h,0,[&](int line) {
                int base = axis ? line : line*w;
                auto at = [&](int i) {
                    if (i<0) i = -1-i;
                    if (i>=extent) i = 2*extent-1-i;
                    return blurred[base+i*stride];
                };
                Vec3d rgb;
                double nir = 0;
                for (int i=-radius; i<=radius; ++i) {
                    Light c = at(i);
                    rgb = rgb+Vec3d(c.rgb);
                    nir += c.nir;
                }
                for (int i=0; i<extent; ++i) {
                    temp[base+i*stride] = {rgb.to_float()*norm,float(nir*norm)};
                    if (i+1==extent) break;
                    Light add = at(i+radius+1), remove = at(i-radius);
                    rgb = rgb+Vec3d(add.rgb)-Vec3d(remove.rgb);
                    nir += double(add.nir)-remove.nir;
                }
            });
            temp.swap(blurred);
        }
    }
    for (size_t i=0; i<image.size(); ++i) image[i] += (blurred[i]-image[i])*fraction;
}

// Sample the Gaussian in the native pixel grid of each band. The pan kernel
// is narrow enough for its spectral replicas to overlap at Nyquist. Constrain
// the even/odd sums so a sampled alternating pattern has exactly the given MTF.
std::vector<float> low_pass(float mtf, float pitch) {
    if (mtf == 1) return {};
    float sigma = std::sqrt(-2*std::log(mtf))/kPi*pitch;
    float response = std::pow(mtf,pitch*pitch);
    int radius = int(std::ceil(4*sigma));
    std::vector<float> weights(radius+1);
    float sum[2]{};
    for (int i=0; i<=radius; ++i) {
        // Normalize each parity relative to its peak to avoid underflow for narrow PSFs.
        weights[i] = std::exp(-0.5f*(i*i-i%2)/(sigma*sigma));
        sum[i%2] += weights[i]*(i ? 2 : 1);
    }
    for (int i=0; i<=radius; ++i)
        weights[i] *= 0.5f*(1+(i%2 ? -response : response))/sum[i%2];
    return weights;
}

// Reflect about pixel boundaries, including when the kernel is wider
// than the swath. The resulting operator is symmetric and conserves flux.
void convolve(std::vector<Light>& image, int w, int h, std::span<const float> weights,
              std::span<const float> guide = {}) {
    if (weights.empty()) return;
    int radius = int(weights.size())-1;
    std::vector<Light> temp(image.size());
    for (int axis=0; axis<2; ++axis) {
        int stride = axis ? w : 1, extent = axis ? h : w;
        if (extent==1) continue;
        auto reflect = [extent](int p) {
            if (p>=0 && p<extent) return p;
            p = (p<0 ? -1-p : p) % (2*extent);
            return p<extent ? p : 2*extent-1-p;
        };
        auto filter = [&](int x, int y) {
            int i = y*w+x, p = axis ? y : x;
            Light result = image[i]*weights[0];
            for (int j=1; j<=radius; ++j) {
                auto sample = [&](int q) {
                    int k = i+(reflect(q)-p)*stride;
                    if (guide.empty()) return image[k];
                    // Pan-resolved structure is shared by all four bands.
                    // Blur only unresolved chroma. Returning rejected weight
                    // to the centre keeps every exchange equal and opposite.
                    float contrast = std::abs(guide[k]-guide[i]) /
                                     std::max(.01f, guide[k]+guide[i]);
                    float keep = smoothstep(.005f, .035f, contrast);
                    return image[k]*(1-keep) + image[i]*keep;
                };
                result += (sample(p-j)+sample(p+j))*weights[j];
            }
            temp[i] = result;
        };
        parallel_for(h,0,[&](int y) { for (int x=0; x<w; ++x) filter(x,y); });
        temp.swap(image);
    }
}

} // namespace

SatelliteImage apply_satellite_sensor(const RenderResult& image, const SatelliteSensorSpec& sensor) {
    int w = image.width, h = image.height;
    size_t n = size_t(w)*h;
    if (w<=0 || h<=0 || n>size_t(INT32_MAX)/4 || image.denoised_hdr.size()!=n || image.nir_850.size()!=n)
        throw std::invalid_argument("Satellite sensor requires matching linear RGB and NIR images");
    if (sensor.line_spread && (!image.pixel_integrated || sensor.pansharpen_ratio!=1 ||
                              sensor.sharpen_strength!=0 || sensor.profile!=SensorProfile::Naip))
        throw std::invalid_argument("A measured response requires native pixel-integrated NAIP samples");
    if ((!sensor.line_spread && !(sensor.mtf_nyquist>0 && sensor.mtf_nyquist<=1)) ||
        !(sensor.pansharpen_ratio>=1 && sensor.pansharpen_ratio<=64) ||
        !(sensor.sharpen_strength>=0 && sensor.sharpen_strength<=1) ||
        sensor.bit_depth<0 || sensor.bit_depth>24 || sensor.snr_ref<0 || !std::isfinite(sensor.snr_ref) ||
        sensor.read_noise_electrons<0 || !std::isfinite(sensor.read_noise_electrons))
        throw std::invalid_argument("Invalid satellite sensor parameters");

    SatelliteImage out{w,h,{},{},sensor};
    out.path_reflectance = {image.path_rgb*image.rgb_to_reflectance,image.path_nir*image.nir_to_reflectance};
    out.panel_reflectance = {image.panel_radiance.xyz()*image.rgb_to_reflectance,
                             image.panel_radiance.w*image.nir_to_reflectance};
    out.gsd_m = image.gsd_m;
    out.rgb.resize(n);
    out.nir_850.resize(n);
    std::vector<Light> ms(n);
    for (size_t i=0; i<n; ++i) ms[i] = {image.denoised_hdr[i],image.nir_850[i]};
    adjacency(ms,w,h,{image.adjacency_rgb,image.adjacency_nir},image.adjacency_sigma_pixels);
    // The traced pixel footprint contributes sinc(pi / (2*pitch)) at the
    // native band's Nyquist frequency. Only apply the remaining optical loss.
    // Point-sampled input buffers still need the full system response.
    auto optics = [&](float pitch) {
        float x = .5f*kPi/pitch;
        float aperture = image.pixel_integrated ? std::sin(x)/x : 1.f;
        return std::min(1.f,sensor.mtf_nyquist/aperture);
    };
    bool signed_kernel = sensor.line_spread &&
        std::any_of(sensor.line_spread->begin(),sensor.line_spread->end(),[](float t) { return t<0; });
    std::vector<Light> native;
    if (sensor.sharpen_strength>0 || signed_kernel) native = ms;
    if (sensor.line_spread) {
        convolve(ms,w,h,*sensor.line_spread);
    } else {
        float pitch = sensor.pansharpen_ratio;
        convolve(ms,w,h,low_pass(optics(1),1));
        if (pitch>1) {
            // Both sensors see the same pixel-integrated radiance. Subtract
            // the pan PSF variance before applying the wider MS response.
            // Guide with surface differences, never a ratio of dark radiances.
            float residual = optics(pitch)/std::pow(optics(1),1/(pitch*pitch));
            std::vector<float> guide(n);
            Light path{image.path_rgb,image.path_nir};
            for (size_t i=0; i<n; ++i) guide[i] = pan(ms[i]-path);
            convolve(ms,w,h,low_pass(std::min(1.f,residual),pitch),guide);
        }
    }

    // Solve N / sqrt(N + read^2) = snr_ref at reflectance 0.30.
    float snr = sensor.snr_ref, read = sensor.read_noise_electrons;
    float gain = 0.5f*snr*(snr+std::hypot(snr,2*read))/0.30f;
    float levels = float((1u<<sensor.bit_depth)-1);
    Seed seed = Seed::from_u64(sensor.seed).child("detector");
    auto detect = [&](size_t i) {
        Light bands = ms[i];
        if (!native.empty()) {
            // Limit digital sharpening to the neighbouring detector range,
            // independently per band. No absolute cap on specular highlights.
            int x = i%w;
            Light lo = native[i], hi = lo, neighbors;
            for (auto k : {x ? i-1 : i, x+1<w ? i+1 : i, i>=size_t(w) ? i-w : i, i+w<n ? i+w : i}) {
                lo = {vmin(lo.rgb,native[k].rgb),std::min(lo.nir,native[k].nir)};
                hi = {vmax(hi.rgb,native[k].rgb),std::max(hi.nir,native[k].nir)};
                neighbors += ms[k];
            }
            // Restore intensity detail without amplifying differences in
            // spectral ratios at mixed pixels. Leave path radiance alone.
            Light surface = bands-Light{image.path_rgb,image.path_nir};
            float signal = luminance(surface.rgb);
            float detail = luminance(bands.rgb-neighbors.rgb*.25f);
            float gain = sensor.sharpen_strength*detail/std::max(signal,.01f);
            bands += surface*clampf(gain,-.5f,.5f);
            bands.rgb = vmin(hi.rgb,vmax(lo.rgb,bands.rgb));
            bands.nir = clampf(bands.nir,lo.nir,hi.nir);
        }
        Rng rng(seed.child(i));
        auto sample = [&](float value) {
            value = std::max(value,0.f);
            // Gaussian shot-noise limit with independent read variance.
            if (gain > 0) value += rng.normal()*std::sqrt(value*gain+read*read)/gain;
            return levels ? std::round(saturate(value)*levels)/levels : std::max(value,0.f);
        };
        for (int b=0; b<3; ++b) out.rgb[i][b] = sample(bands.rgb[b]*image.rgb_to_reflectance[b]);
        out.nir_850[i] = sample(bands.nir*image.nir_to_reflectance);
    };
    parallel_for(h,0,[&](int y) { for (size_t i=size_t(y)*w, end=i+w; i<end; ++i) detect(i); });
    return out;
}

} // namespace sierra
