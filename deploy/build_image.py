"""Build the pipeline image and push it to ECR.

    python -m deploy.build_image               # build + push (needs Docker running)
    python -m deploy.build_image --skip-push   # build locally only

Creates the ECR repository if missing, with a lifecycle policy that keeps only
the newest few images so storage costs stay near zero. The image is tagged with
the current git commit, so every pipeline run can be traced to exact code.
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import time
from pathlib import Path

from deploy.config import DeployConfig, load_config

IMAGE_URI_FILE = Path(__file__).with_name(".image_uri")  # the pipeline image


def image_tag(base_tag: str, target: str) -> str:
    """Pipeline image keeps the plain git tag; other targets get a suffix (abc123-sagemaker)."""
    return base_tag if target == "pipeline" else f"{base_tag}-{target}"


def uri_file(target: str) -> Path:
    """Where the pushed image URI is remembered (pipeline: .image_uri, else .<target>_image_uri)."""
    return IMAGE_URI_FILE if target == "pipeline" else IMAGE_URI_FILE.with_name(f".{target}_image_uri")


def git_tag() -> str:
    """Short commit hash, with -dirty if there are uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return time.strftime("%Y%m%d-%H%M%S")
    return f"{sha}-dirty" if dirty else sha


def lifecycle_policy(keep_last: int) -> dict:
    return {
        "rules": [{
            "rulePriority": 1,
            "description": f"Keep only the newest {keep_last} images",
            "selection": {
                "tagStatus": "any",
                "countType": "imageCountMoreThan",
                "countNumber": keep_last,
            },
            "action": {"type": "expire"},
        }]
    }


def build_command(image_uri: str, target: str) -> list[str]:
    # SageMaker instances are x86-64, whatever machine you build on.
    # --provenance=false: otherwise Docker pushes extra untagged "attestation" entries
    # alongside the image, which clutter ECR and count against the retention limit.
    return ["docker", "build", "--platform", "linux/amd64", "--provenance=false",
            "--target", target, "-t", image_uri, "."]


def push_command(image_uri: str, target: str) -> list[str]:
    """Build AND push in one go, in the classic Docker manifest format.

    Docker Desktop's default is the newer OCI format. ECR and SageMaker pipeline
    steps accept it, but SageMaker *endpoints* (CreateModel) reject it with
    "Unsupported manifest media type application/vnd.oci.image.manifest.v1+json".
    oci-mediatypes=false forces the format endpoints accept.
    """
    return ["docker", "buildx", "build", "--platform", "linux/amd64", "--provenance=false",
            "--target", target, "--output", f"type=registry,name={image_uri},oci-mediatypes=false",
            "."]


def ensure_repository(ecr, cfg: DeployConfig) -> None:
    try:
        ecr.describe_repositories(repositoryNames=[cfg.ecr_repository])
        print(f"ECR repository exists: {cfg.repository_uri}")
    except ecr.exceptions.RepositoryNotFoundException:
        ecr.create_repository(
            repositoryName=cfg.ecr_repository,
            imageScanningConfiguration={"scanOnPush": True},
        )
        print(f"Created ECR repository: {cfg.repository_uri}")
    ecr.put_lifecycle_policy(
        repositoryName=cfg.ecr_repository,
        lifecyclePolicyText=json.dumps(lifecycle_policy(cfg.keep_last_images)),
    )


def docker_login(ecr, cfg: DeployConfig) -> None:
    token = ecr.get_authorization_token()["authorizationData"][0]["authorizationToken"]
    user, password = base64.b64decode(token).decode().split(":", 1)
    subprocess.run(
        ["docker", "login", "--username", user, "--password-stdin", cfg.registry],
        input=password, text=True, check=True,
    )


def main() -> None:
    import boto3

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", default="pipeline", help="Dockerfile stage (default: pipeline)")
    parser.add_argument("--skip-push", action="store_true", help="build only, do not push to ECR")
    args = parser.parse_args()

    cfg = load_config()
    uri = cfg.image_uri(image_tag(git_tag(), args.target))
    print(f"Building {uri}")

    if args.skip_push:
        subprocess.run(build_command(uri, args.target), check=True)
        print("Built locally; skipped push.")
        return

    ecr = boto3.client("ecr", region_name=cfg.region)
    ensure_repository(ecr, cfg)
    docker_login(ecr, cfg)
    subprocess.run(push_command(uri, args.target), check=True)
    uri_file(args.target).write_text(uri)
    print(f"\nPushed: {uri}\n(also saved to {uri_file(args.target).name})")


if __name__ == "__main__":
    main()
