# Models

Place your pre-trained pickle files here:

- `csp_model.pkl` - fitted CSP transformer (must implement `.transform(X)`)
- `svm_model.pkl` - fitted linear SVM classifier (must implement `.predict(features)`)

These are loaded automatically by `utils.load_models()` when the app starts.
