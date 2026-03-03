"""Smoke test: train severity model and run predictions."""
import os
import numpy as np
from models.severity.ml_scorer import MLSeverityScorer, generate_training_data

# Generate synthetic training data
print("Generating synthetic training data...")
X, y = generate_training_data(n_samples=5000, seed=42)
print(f"  X shape: {X.shape}, y shape: {y.shape}")
unique, counts = np.unique(y, return_counts=True)
print(f"  Label distribution: {dict(zip(unique.tolist(), counts.tolist()))}")

# Train the model
print("\nTraining Random Forest...")
scorer = MLSeverityScorer()
scorer.train(X, y, n_estimators=200, max_depth=12)

# Save weights
os.makedirs("models/severity/weights", exist_ok=True)
scorer.save("models/severity/weights/severity_rf.joblib")
print("  Model saved to models/severity/weights/severity_rf.joblib")

# Run predictions
print("\n--- Predictions ---")
tests = [
    {"delta_t": 25.0, "component_type": "motor", "max_temp": 65.0},
    {"delta_t": 5.0, "component_type": "bearing", "max_temp": 40.0},
    {"delta_t": 50.0, "component_type": "transformer", "max_temp": 95.0},
    {"delta_t": 2.0, "component_type": "server_rack", "max_temp": 30.0},
]
for t in tests:
    result = scorer.predict(**t)
    print(f"  delta_t={t['delta_t']}, component={t['component_type']}, max_temp={t['max_temp']}")
    print(f"    -> label={result['label']}, score={result['score']:.1f}, confidence={result['confidence']:.3f}")

# Feature importance
print("\nTop 5 Feature Importances:")
imp = scorer.get_feature_importance()
if imp:
    for name, val in sorted(imp.items(), key=lambda x: -x[1])[:5]:
        print(f"  {name}: {val:.4f}")

# Verify the saved model loads
print("\nLoading saved model...")
scorer2 = MLSeverityScorer("models/severity/weights/severity_rf.joblib")
r = scorer2.predict(delta_t=30.0, component_type="motor", max_temp=70.0)
print(f"  Loaded model prediction: label={r['label']}, score={r['score']:.1f}")
print("\nDONE - severity model works end to end.")
