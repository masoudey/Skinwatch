# ML data registry

Curated datasets live under `ml/data/` with clear separation between raw, interim, and processed assets.

```
ml/data/
  raw/
    text/
    images/
    audio/
  interim/
    cleaned/
    splits/
  processed/
    nlu/
    rag_chunks/
    audio_features/
    image_features/
  labels/
  datasheets/
```

Keep new datasets in `raw/` and document provenance under `datasheets/`.
