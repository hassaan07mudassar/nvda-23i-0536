# Kubernetes demo (minikube 1.39, Kubernetes 1.37, offline mode)
`k8s/app.yaml` applied: Deployment (startup/liveness `/health`, readiness `/ready`), Service, PVC, HPA (1-3, CPU 70%).
- 1 replica became Ready (model trained in-pod from the `nvda-data` ConfigMap).
- `kubectl scale deploy/nvda --replicas=3`: 3/3 pods Ready; Service endpoints listed all three pod IPs; `/ready` answered through `port-forward`.
- Not verified: the HPA reported `cpu: <unknown>` because minikube has no metrics-server, so autoscaling itself never triggered.
- Replay mode must stay at 1 replica (each pod keeps its own decision store, so two pods would both submit the same event).
