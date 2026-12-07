"""Build, verify, score, and serve a portfolio release."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from urllib.parse import urlsplit

from .artifacts import create_bundle, score_csv, verify_bundle
from .catalog import BY_SLUG, PROJECTS


class ArtifactHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        if urlsplit(self.path).path not in {"/manifest.json", "/summary.json", "/results.csv"}:
            self.send_error(404)
            return None
        return super().send_head()


def serve(bundle, host, port):
    manifest = verify_bundle(bundle)
    if manifest["kind"] != "batch":
        raise ValueError("Extract browser.zip and serve its contents with a static web server.")
    handler = partial(ArtifactHandler, directory=str(bundle.resolve()))
    with ThreadingHTTPServer((host, port), handler) as server:
        print(f"Serving {manifest['project']} at http://{host}:{server.server_port}/summary.json", flush=True)
        server.serve_forever()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="List runnable project IDs")
    build = commands.add_parser("run", help="Build immutable release files")
    build.add_argument("project", choices=["all", *BY_SLUG])
    build.add_argument("--output", type=Path, default=Path("runs"))
    check = commands.add_parser("verify", help="Check a release and its artifacts")
    check.add_argument("bundle", type=Path)
    score = commands.add_parser("score", help="Write predictions from the released model and a feature CSV")
    score.add_argument("bundle", type=Path)
    score.add_argument("input", type=Path)
    score.add_argument("--output", type=Path, default=Path("predictions.csv"))
    server = commands.add_parser("serve", help="Serve the validated JSON and CSV release over HTTP")
    server.add_argument("bundle", type=Path)
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    try:
        if args.action == "list":
            for project in PROJECTS:
                print(f"{project.slug}\t{project.title}")
        elif args.action == "run":
            projects = PROJECTS if args.project == "all" else [BY_SLUG[args.project]]
            for project in projects:
                print(create_bundle(project, args.output).resolve(), flush=True)
        elif args.action == "verify":
            manifest = verify_bundle(args.bundle)
            print(f"Verified {manifest['project']} {manifest['run_id']}")
        elif args.action == "score":
            score_csv(args.bundle, args.input, args.output)
            print(args.output.resolve())
        elif args.action == "serve":
            serve(args.bundle, args.host, args.port)
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
