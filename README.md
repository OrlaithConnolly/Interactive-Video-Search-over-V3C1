# Interactive-Video-Search-over-V3C1
This repo contains my assignement 2 submission for my Search Technologies module in DCU. This search engine was used for finding exact shots in a collection of 1,000 videos from a Vimeo Creative Commons Collection that contained approximately 127 hours/141,156 shots.

## How it Works
<img width="1927" height="882" alt="image" src="https://github.com/user-attachments/assets/422ea88c-8811-4d12-9bb7-c31af5a54b20" />

## What it can do:
- Tex-to-image search:
  by typing a description of a shot it will return shots that potentially match that description by using SigLIP video-language embeddings
- Screenshot search:
    as it says on the tin, copy and paste a screenshot and it will return the clips that potentially contain that image
- Speech search:
  by using Whisper transcripts and BM25, you can match transcript/speach to videos including video titles, tags and descriptions
- DRES submission
  submits a shot to a evalutation server from the page/command line

## Setup
```
python -m venv .venv  
.venv\Scripts\activate  
pip install -r requirements.txt  
```
### Data
The code expects the V3C1 sample in a folder named assignment2_data/:
```
assignment2_data/
  msb/                 # master shot         
  thumbnails/          # one zip of shot<v3cId>_<n>.png thumbnails per video       
  whisper/             # <v3cId>.vtt        
  videos_480p/         # <v3cId>.mp4       
  videos_metadata.csv
```
I used a 1,000-video sample that was provided by the course through a download script. The full V3C1 dataset is available to researchers under the V3C data agreement, and the Whisper transcripts are published on Zenodo (record 7383303).

## Usage
```
python build_shots.py                         # -> shots.csv  
python embed_thumbnails.py --model siglip     # -> clip_vectors_siglip.npy, clip_shots_siglip.csv  
python search_app.py --model siglip       
Use --model b32 for the faster CLIP ViT-B-32 model, and --limit 10 on embed_thumbnails.py
```

## DRES
copy the dres_config.example.json to dres_config.json and fill in the server and your login information
note: without the file - submissions are only dry runs and won't actually submit

```
python dres_client.py                                     # list evaluations
python dres_client.py 00031 41250 43880                   # submit video, start ms, end ms
python dres_client.py <evaluation id> 00031 41250 43880   # submit to a named evaluation
```

## Results
| Measure | Value |
| --- | --- |
| Shots indexed | 141,156 |
| Shot table | 4.8 MB |
| Visual index, CLIP ViT-B-32 (512-d) | 289 MB, about 2 hours to build |
| Visual index, SigLIP ViT-B-16 (768-d) | 434 MB, about 6 hours to build (overnight) |
| Application start-up | about 2 minutes |
| Search, typed query to results shown | 0.5–1 s |

All timings are on a Surface Laptop 4 (Intel i5-1145G7), with no GPU.

SigLIP ranked the correct shots higher than CLIP ViT-B-32 in our practice searches, so it was used for the live evaluation.

### Limitations and next steps
- one keyframe per shot misses motion and events over time
- neighbours shots often look almost identical
- on-screen text isnt indexed

### Built with
OpenCLIP, PyTorch, NumPy, Pillow, Flask, DRES, and Whisper transcripts for V3C1.
