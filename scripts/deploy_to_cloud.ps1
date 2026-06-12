$ErrorActionPreference = "Stop"

# Parameters
$PROJECT_ID = gcloud config get-value project
$REGION = "europe-west1"
$REPOSITORY = "ml-api-repo"
$IMAGE = "cancer-detection-inference-api"
$TAG = "v1"
$SERVICE_NAME = "cancer-detection-inference-api"

# Construct image URI
$IMAGE_URI = "$REGION-docker.pkg.dev/$PROJECT_ID/$REPOSITORY/$IMAGE`:$TAG"

#Write-Host "Using image URI:"
#Write-Host $IMAGE_URI
#Write-Host ""

# Set active Google Cloud project
#Write-Host "Setting Google Cloud project to $PROJECT_ID"
#gcloud config set project $PROJECT_ID

# Build Docker image
#Write-Host "Building Docker image..."
#docker.exe build -t $IMAGE_URI .

# Push image to Artifact Registry
#Write-Host "Pushing Docker image to Artifact Registry..."
#docker.exe push $IMAGE_URI

# Deploy to Cloud Run
#Write-Host "Deploying to Cloud Run..."
#gcloud run deploy $SERVICE_NAME `
#    --image $IMAGE_URI `
#    --region $REGION `
#    --platform managed `
#    --allow-unauthenticated `
#    --memory 1Gi `
#    --cpu 1

# Get service URL
Write-Host "Fetching Cloud Run service URL..."
$SERVICE_URL = gcloud run services describe $SERVICE_NAME `
    --region $REGION `
    --format="value(status.url)"

Write-Host ""
Write-Host "Deployment complete."
Write-Host "Service URL:"
Write-Host $SERVICE_URL

Write-Host ""
Write-Host "Health endpoint:"
Write-Host "$SERVICE_URL/health"