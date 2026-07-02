Baseline 1D CNN（10 epochs）:
- Best Test Accuracy: 0.7805
- Model checkpoint: results/models/best_model.pth


## Baseline v1
- Model: 3-layer 1D CNN
- Epochs: 10
- Best Test Accuracy: 0.7805
- Macro F1: 0.7850

### Per-class F1
- WALKING: 0.98
- WALKING_UPSTAIRS: 0.95
- WALKING_DOWNSTAIRS: 0.93
- SITTING: 0.65
- STANDING: 0.70
- LAYING: 0.50

### Observation
Dynamic activities are recognized well, while static activities (SITTING, STANDING, LAYING) are more easily confused.