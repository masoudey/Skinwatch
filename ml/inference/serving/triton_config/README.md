# Triton Inference Server Configuration

Configuration files for deploying SkinWatch ONNX models on NVIDIA Triton
Inference Server.

## Model Repository Layout

```
model_repository/
  intent_classifier/
    config.pbtxt
    1/
      model.onnx
  ner_tagger/
    config.pbtxt
    1/
      model.onnx
  vision_classifier/
    config.pbtxt
    1/
      model.onnx
```

## Export Models

```bash
# Export all ONNX models
python -m ml.inference.export.export_onnx --model-type intent \
  --model-path ml/models/nlu/intent \
  --output model_repository/intent_classifier/1/model.onnx

python -m ml.inference.export.export_onnx --model-type ner \
  --model-path ml/models/nlu/ner \
  --output model_repository/ner_tagger/1/model.onnx

python -m ml.inference.export.export_onnx --model-type vision \
  --model-path ml/models/vision/classifier \
  --output model_repository/vision_classifier/1/model.onnx
```

## Run Triton Server

```bash
docker run --gpus all --rm \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v $(pwd)/model_repository:/models \
  nvcr.io/nvidia/tritonserver:24.05-py3 \
  tritonserver --model-repository=/models
```

Endpoints:
- HTTP: `localhost:8000`
- gRPC: `localhost:8001`
- Metrics: `localhost:8002/metrics`
