# MD Simulation Pipeline — FastAPI

Convert your bash pipeline into a web API + UI.

---

## Project Structure

```
md-simulations/
├── gromacs/                          # GROMACS submodule (unchanged)
├── data/
│   ├── run_md_pipeline_general.sh    # Your existing pipeline script (unchanged)
│   ├── run_mmgbsa_module.sh          # Your existing MM/GBSA script (unchanged)
│   └── <job_id>/                     # Auto-created per job
├── md-api/
│   ├── main.py                       # FastAPI app
│   ├── static/
│   │   └── index.html                # Web UI
│   ├── requirements.txt
│   └── Dockerfile_fastapi            # New Dockerfile
```

---

## Build & Run

### Build Docker image
```bash
cd ~/md-simulations
docker build -f md-api/Dockerfile_fastapi -t md-pipeline-api .
```

### Run container (with GPU)
```bash
docker run --gpus all \
  -p 8000:8000 \
  -v $(pwd)/data:/workspace/data \
  md-pipeline-api
```

### Open in browser
```
http://localhost:8000
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/pipeline/run` | Start full MD pipeline |
| `POST` | `/api/mmgbsa/run/{job_id}` | Run MM/GBSA on existing job |
| `GET`  | `/api/jobs` | List all jobs |
| `GET`  | `/api/jobs/{job_id}/status` | Poll job status + progress |
| `GET`  | `/api/jobs/{job_id}/logs?tail=100` | Fetch log lines |
| `GET`  | `/api/jobs/{job_id}/results` | List result files + binding energy |
| `GET`  | `/api/jobs/{job_id}/download/{filename}` | Download a file |
| `DELETE` | `/api/jobs/{job_id}` | Delete job folder |
| `GET`  | `/api/health` | Check tool availability |

### Submit pipeline (curl example)
```bash
# Complex mode (single PDB)
curl -X POST http://localhost:8000/api/pipeline/run \
  -F "mode=complex" \
  -F "pdb_file=@protein_ligand_complex.pdb"

# Separate mode
curl -X POST http://localhost:8000/api/pipeline/run \
  -F "mode=separate" \
  -F "pdb_file=@protein.pdb" \
  -F "ligand_file=@ligand.sdf"

# Response: {"job_id": "a3f92b01", "status": "queued"}
```

### Poll status
```bash
curl http://localhost:8000/api/jobs/a3f92b01/status
# {"status": "running", "step": "NVT equilibration", "progress": 70}
```

---

## How Job IDs Work

Each pipeline run gets a unique 8-character job ID (e.g. `a3f92b01`).
Files are stored at `/workspace/data/<job_id>/`.
Status is persisted to `/workspace/data/<job_id>/job_status.json` so it
survives container restarts.

---

## Web UI Features

- **Run Pipeline** — upload files, choose mode, launch
- **Jobs** — list all jobs with status, progress bar, quick-delete
- **Monitor** — live log streaming + animated pipeline step visualization
- **Results** — binding energy (ΔG), download XVG + MM/GBSA files
- **Health Check** — verify gmx, acpype, obabel, gmx_MMPBSA are available
