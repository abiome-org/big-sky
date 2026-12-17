"""Inspect Big Sky plant and material catalogs."""

import argparse
import json

from .index import KnowledgeIndex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list species identifiers and names")
    commands.add_parser("show", help="print a complete plant profile").add_argument("species_id")
    query = commands.add_parser("query", help="filter plant profiles")
    query.add_argument("--region", help="region tag (front_range, sierra_nevada) or state code (CO, CA)")
    query.add_argument("--habit", help="growth habit such as tree, shrub or grass")
    commands.add_parser("materials", help="print material profiles")
    args = parser.parse_args()
    try:
        index = KnowledgeIndex()
        if args.command == "list":
            data = [
                {k: s[k] for k in ("species_id", "scientific_name", "common_name")}
                for s in index.species
            ]
        elif args.command == "show":
            data = index.show(args.species_id)
        elif args.command == "query":
            data = index.query(args.region, args.habit)
        else:
            data = index.materials
        print(json.dumps(data, indent=2, ensure_ascii=False))
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
