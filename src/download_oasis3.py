"""Download brainmask.mgz and aparc+aseg.mgz for N random OASIS-3 subjects (one FreeSurfer session each).

Requirements:
  * an approved OASIS-3 account on NITRC-IR
  * the FreeSurfer list exported from NITRC-IR (CSV with columns 'FS_FSDATA ID' and 'Subject')
  * a temporary access token: log in at nitrc.org/ir, open /ir/data/services/tokens/issue
    and set the environment variables NITRC_ALIAS and NITRC_SECRET (never commit them).
Uses the official OASIS download script: https://github.com/NrgXnat/oasis-scripts
"""
import argparse
import getpass
import glob
import os
import shutil
import subprocess

import pandas as pd

SCRIPT_URL = ("https://raw.githubusercontent.com/NrgXnat/oasis-scripts/master/"
              "download_freesurfer/download_oasis_freesurfer.sh")


def main(csv, out_root, n, seed):
    df = pd.read_csv(csv)
    df = df[df["Subject"].str.startswith("OAS3")]
    first = df.sort_values("FS_FSDATA ID").drop_duplicates("Subject")
    chosen = first.sample(n=n, random_state=seed)["FS_FSDATA ID"].tolist()

    subprocess.run(f"wget -q {SCRIPT_URL} -O dl.sh", shell=True, check=True)
    alias = os.environ.get("NITRC_ALIAS") or input("alias: ").strip()
    secret = os.environ.get("NITRC_SECRET") or getpass.getpass("secret: ").strip()

    os.makedirs(out_root, exist_ok=True)
    for i, fsid in enumerate(chosen, 1):
        sid = fsid.replace("Freesurfer53", "MR")
        dest = f"{out_root}/{sid}"
        if os.path.exists(f"{dest}/brainmask.mgz") and os.path.exists(f"{dest}/aparc+aseg.mgz"):
            print(i, sid, "already done"); continue
        shutil.rmtree("fs_tmp", ignore_errors=True)
        pd.DataFrame({"freesurfer_id": [fsid]}).to_csv("one.csv", index=False, lineterminator="\n")
        subprocess.run(["bash", "dl.sh", "one.csv", "fs_tmp", alias],
                       input=secret + "\n", text=True, capture_output=True)
        bm = glob.glob("fs_tmp/**/brainmask.mgz", recursive=True)
        ag = glob.glob("fs_tmp/**/aparc+aseg.mgz", recursive=True)
        if bm and ag:
            os.makedirs(dest, exist_ok=True)
            shutil.copy(bm[0], dest); shutil.copy(ag[0], dest)
            print(i, sid, "saved")
        else:
            print(i, sid, "FAILED")
        shutil.rmtree("fs_tmp", ignore_errors=True)
    print("DONE. Subjects saved:", len(os.listdir(out_root)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="FreeSurfer list exported from NITRC-IR")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.csv, a.out, a.n, a.seed)
