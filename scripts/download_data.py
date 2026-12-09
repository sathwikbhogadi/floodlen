"""Download only an explicitly selected official GRD shard."""
import argparse
from pathlib import PurePosixPath


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--file", help="Exact train_GRD/...tar or test_GRD/...tar path")
    args = parser.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    repo = "orion-ai-lab/Kuro-Siwo-Webdataset"
    if args.list:
        for name in HfApi().list_repo_files(repo, repo_type="dataset"):
            if name.startswith(("train_GRD/", "test_GRD/")) and name.endswith(".tar"):
                print(name)
    elif args.file:
        path = PurePosixPath(args.file)
        if len(path.parts) != 2 or path.parts[0] not in {"train_GRD", "test_GRD"} or path.suffix != ".tar":
            parser.error("Select an exact labelled GRD shard path from --list")
        print(hf_hub_download(repo, args.file, repo_type="dataset", local_dir="data/kuro"))
    else:
        parser.error("Use --list or --file")


if __name__ == "__main__":
    main()
