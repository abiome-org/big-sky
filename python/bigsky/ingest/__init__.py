"""Remote sources and photographic observations."""


def session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util import Retry

    client = requests.Session()
    client.headers["User-Agent"] = "BigSky/0.1 (geospatial project ingestion; python-requests)"
    client.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=2,
                backoff_factor=1,
                status_forcelist=(429, 502, 503, 504),
                respect_retry_after_header=False,
            )
        ),
    )
    return client


SOURCES = ("3dep", "naip", "sentinel2", "osm", "street")


def ingest(project, sources=SOURCES, street_dir=None, lidar_dir=None, soil_dir=None):
    from . import osm, stac, street_level

    if lidar_dir and "lidar" not in sources:
        raise ValueError("Include lidar in --sources when specifying --lidar-dir")
    if soil_dir and "soilgrids" not in sources:
        raise ValueError("Include soilgrids in --sources when specifying --soil-dir")
    unknown = set(sources) - set(SOURCES) - {"lidar", "regional_dem", "soilgrids"}
    if unknown:
        raise ValueError(f"Unknown sources: {sorted(unknown)}")
    with session() as client:
        for source in sources:
            if source == "street":
                result = street_level.ingest(project, client, street_dir)
            elif source == "osm":
                result = osm.ingest(project, client)
            elif source == "lidar":
                from . import lidar

                result = lidar.ingest(project, client, lidar_dir)
            elif source == "soilgrids":
                from .. import soil

                result = soil.ingest(project, soil_dir)
            else:
                result = stac.ingest(project, client, source)
            if (
                source == "3dep"
                and "lidar" in project.config["provenance"]
                and result != project.config["provenance"].get("3dep")
            ):
                # The derived top raster must belong to the current ground survey.
                (project.ingested / "lidar_top.tif").unlink(missing_ok=True)
                project.config["provenance"].pop("lidar", None)
            project.config["provenance"][source] = result
            project.save()
            print(f"Ingested {source}", flush=True)
