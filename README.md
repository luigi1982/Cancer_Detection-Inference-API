# Cancer Detection Inference API

A containerized FastAPI application for serving a deep learning image classification model through a REST API.

The project demonstrates an end-to-end inference workflow for a computer vision model, including image preprocessing, API development, Docker containerization, automated testing, CI, and cloud deployment.

> **Disclaimer:** This project is intended for educational and portfolio purposes only.

## Features

* REST API built with FastAPI
* Image upload endpoint for model inference
* Deterministic preprocessing pipeline for inference
* PyTorch-based prediction workflow
* Health check endpoint
* Dockerized application
* Automated tests with `pytest`
* GitHub Actions CI workflow
* Optional deployment to Google Cloud Run
* PowerShell smoke test scripts for local and deployed endpoints

## Project Structure

```text
Cancer_Detection-Inference-API/
├── app/
│   ├── main.py
│   ├── inference.py
│   └── preprocessing.py
├── model/
│   └── src/
│       └── model.py
├── artifacts/
│   └── simple_vit.pth
├── tests/
│   ├── test_api.py
│   └── test_preprocessing.py
├── scripts/
│   ├── test_endpoints.ps1
│   └── deploy_to_cloud.ps1
├── .github/
│   └── workflows/
│       └── ci.yml
├── Dockerfile
├── pyproject.toml
└── README.md
```

## API Endpoints

### `GET /health`

Checks whether the API is running and returns basic service information.

Example:

```bash
curl http://localhost:8080/health
```

Example response:

```json
{
  "status": "ok",
  "model_version": "simple-vit-v1"
}
```

### `POST /predict`

Accepts an uploaded image and returns the model prediction.

Example:

```bash
curl -X POST \
  -F "file=@test_image.png" \
  http://localhost:8080/predict
```

Example response:

```json
{
  "prediction": true,
  "label": "tumor",
  "confidence": 0.8732,
  "model_version": "simple-vit-v1",
  "inference_time_ms": 21.48
}
```

The API expects an image file, for example a PNG or JPEG image. Uploaded images are converted to RGB, resized to the model input size, normalized, and passed to the model for inference.

## Local Development

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Cancer_Detection-Inference-API.git
cd Cancer_Detection-Inference-API
```

### 2. Create and activate a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install the project

```bash
pip install --upgrade pip
pip install ".[dev]"
```

The `dev` dependencies include packages used for testing, such as `pytest` and `httpx`.

## Running the API Locally

Start the FastAPI application with:

```bash
uvicorn app.main:app --reload
```

By default, the API is available at:

```text
http://127.0.0.1:8000
```

You can open the interactive FastAPI documentation at:

```text
http://127.0.0.1:8000/docs
```

## Running with Docker

Build the Docker image:

```bash
docker build -t cancer-detection-inference-api .
```

Run the container:

```bash
docker run -p 8080:8080 cancer-detection-inference-api
```

The API is then available at:

```text
http://localhost:8080
```

Test the health endpoint:

```bash
curl http://localhost:8080/health
```

## Smoke Testing the Running API

A simple PowerShell script can be used to test whether the running API responds correctly.

Run:

```powershell
.\scripts\test_endpoints.ps1
```

The script tests:

* `GET /health`
* `POST /predict`

Make sure the API is running before executing the script.

## Running Tests

Run the test suite with:

```bash
pytest -v
```

The tests check core API and preprocessing behavior, including:

* health endpoint response
* image upload handling
* invalid file rejection
* preprocessing output shape
* invalid image handling

## Continuous Integration

This project uses GitHub Actions for CI.

The CI workflow runs automatically on pushes and pull requests. It performs the following checks:

1. Checks out the repository
2. Sets up Python
3. Installs the project with development dependencies
4. Runs the test suite
5. Builds the Docker image

The workflow file is located at:

```text
.github/workflows/ci.yml
```

## Cloud Deployment

The API can be deployed to Google Cloud Run as a containerized service.

The general deployment workflow is:

```text
Build Docker image
Push image to Google Artifact Registry
Deploy image to Google Cloud Run
Test public API endpoint
```

A PowerShell deployment script is provided at:

```text
scripts/deploy_to_cloud.ps1
```

Run it from the project root:

```powershell
.\scripts\deploy_to_cloud.ps1
```

After deployment, the script prints the Cloud Run service URL.

Example:

```text
https://cancer-detection-inference-api-xxxxx-ew.a.run.app
```

You can test the deployed API with:

```powershell
curl.exe https://YOUR_SERVICE_URL/health
```

and:

```powershell
curl.exe -X POST `
  -F "file=@test_image.png" `
  https://YOUR_SERVICE_URL/predict
```

## Configuration

Important configuration values are defined in the application code and deployment scripts, including:

* model artifact path
* model version
* image input size
* normalization mean and standard deviation
* Cloud Run region
* Artifact Registry repository
* Docker image name
* service name

For reproducible inference, the preprocessing pipeline used during deployment should match the deterministic parts of the preprocessing used during training.

## Limitations

* The model is intended for demonstration and educational purposes only.
* Predictions are only meaningful for images from the same type of distribution as the training data.
* The API does not perform medical validation.
* The current service does not include authentication.
* The current deployment is optimized for simplicity rather than high-throughput production use.

## Future Improvements

Possible extensions include:

* Add authentication for protected API access
* Add structured request and response schemas
* Add model versioning
* Add experiment tracking with MLflow
* Add batch prediction support
* Add structured logging for monitoring
* Add latency and error metrics
* Add a simple frontend for image upload
* Move deployment from local scripts to GitHub Actions
* Store model artifacts externally instead of bundling them into the Docker image

## License

Add your chosen license here.
