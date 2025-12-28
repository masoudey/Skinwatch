# Hugging Face Spaces deployment

1. Create a new **Docker** space named `skinwatch-api`.
2. Upload the repository root (or mirror via Git) so the root `Dockerfile` builds the FastAPI service.
3. Define the following secrets in the Space settings:
   - `DATABASE_URL`: `postgresql://neondb_owner:npg_1sgtAOV2MNaI@ep-ancient-mountain-agrfgxbk-pooler.c-2.eu-central-1.aws.neon.tech/neondb?sslmode=require&channel_binding=require`
   - `MINIO_ENDPOINT`: `https://huggingface.co/api/spaces/...` (or leave empty if using presigned S3 URLs)
   - `JWT_SECRET`, `LLM_URL`, `VLM_URL`, `WHISPER_URL` as needed.
4. Add `Spacefile` to reference the Docker build, then push. The FastAPI docs will be available at `https://<space>.hf.space/docs`.
