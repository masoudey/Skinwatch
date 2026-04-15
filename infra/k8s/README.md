# SkinWatch Kubernetes Deployment

This directory provides a production-oriented Kubernetes setup using Kustomize overlays.

## Structure

- `base/`: shared manifests (Deployments, Services, StatefulSet, HPA, PDB, NetworkPolicies, quotas, service accounts).
- `overlays/staging/`: staging-specific replicas, hosts, and scaling limits.
- `overlays/prod/`: production-specific replicas, hosts, and scaling limits.

## Prerequisites

1. Kubernetes cluster (v1.26+ recommended).
2. `kubectl` with cluster access.
3. Ingress controller (`ingress-nginx`) installed.
4. Metrics server installed (required by HPA).
5. StorageClass named `standard` (or patch PVC storageClass names).
6. TLS secrets for ingress hosts.

## Required customization before first deploy

1. Replace placeholder image names/tags in overlay `kustomization.yaml` files.
2. Replace placeholder values in `base/secrets.yaml`.
3. Update ingress hosts and TLS secret names in overlay `patch-ingress.yaml`.
4. Review `base/configmaps.yaml` endpoints (LLM/VLM/ASR/Temporal/OTEL).

## Validate manifests

```bash
kubectl kustomize infra/k8s/overlays/staging > /tmp/skinwatch-staging.yaml
kubectl kustomize infra/k8s/overlays/prod > /tmp/skinwatch-prod.yaml
```

## Deploy

```bash
kubectl apply -k infra/k8s/overlays/staging
kubectl apply -k infra/k8s/overlays/prod
```

## Rollout checks

```bash
kubectl -n skinwatch get deploy,sts,svc,ingress,hpa,pdb
kubectl -n skinwatch get pods -o wide
kubectl -n skinwatch describe hpa skinwatch-api
```
