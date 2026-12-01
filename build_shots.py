import csv
import io
import os
import zipfile

DATA = "assignment2_data"
MSB_ZIP = os.path.join(DATA, "msb.zip")
OUT = "shots.csv"


def msb_files():
    found = False
    for folder, _, files in os.walk(DATA):
        for name in sorted(files):
            if name.endswith(".tsv"):
                found = True
                with open(os.path.join(folder, name), encoding="utf-8") as f:
                    yield name[:-4], f.read()
    if not found and os.path.exists(MSB_ZIP):
        with zipfile.ZipFile(MSB_ZIP) as z:
            for name in sorted(z.namelist()):
                if name.endswith(".tsv"):
                    yield os.path.basename(name)[:-4], z.read(name).decode("utf-8")
    if not found and not os.path.exists(MSB_ZIP):
        print("No .tsv files or msb.zip found under", os.path.abspath(DATA))


rows = []
for v3c_id, text in msb_files():
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    for n, r in enumerate(reader, start=1):
        rows.append([
            v3c_id,
            n,
            # ms = seconds × 1000
            round(float(r["starttime"]) * 1000),
            round(float(r["endtime"]) * 1000),
            int(r["startframe"]),
            int(r["endframe"]),
        ])

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["v3cId", "shot", "start_ms", "end_ms", "start_frame", "end_frame"])
    w.writerows(rows)

videos = len({r[0] for r in rows})
print(f"Wrote {len(rows)} shots from {videos} videos to {OUT}")
print("First 3 rows:", rows[:3])
