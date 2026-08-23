import { useEffect, useState } from "react";
import "./index.css";

const API_URL =
  import.meta.env.VITE_API_URL ||
  "http://127.0.0.1:8000";

function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [gradcamUrl, setGradcamUrl] = useState(null);

  const [result, setResult] = useState(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [apiStatus, setApiStatus] = useState("checking");

  useEffect(() => {
    checkHealth();
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }

      if (gradcamUrl) {
        URL.revokeObjectURL(gradcamUrl);
      }
    };
  }, [previewUrl, gradcamUrl]);

  async function checkHealth() {
    try {
      const response = await fetch(
        `${API_URL}/health`
      );

      if (!response.ok) {
        throw new Error("API unavailable");
      }

      const data = await response.json();

      setApiStatus(
        data.status === "healthy"
          ? "healthy"
          : "degraded"
      );
    } catch {
      setApiStatus("offline");
    }
  }

  function handleFileChange(event) {
    const selectedFile =
      event.target.files?.[0];

    if (!selectedFile) {
      return;
    }

    setFile(selectedFile);
    setResult(null);
    setError("");

    if (gradcamUrl) {
      URL.revokeObjectURL(gradcamUrl);
      setGradcamUrl(null);
    }

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }

    const lowerName =
      selectedFile.name.toLowerCase();

    const canPreview =
      selectedFile.type.startsWith("image/") &&
      !lowerName.endsWith(".dcm");

    if (canPreview) {
      setPreviewUrl(
        URL.createObjectURL(selectedFile)
      );
    } else {
      setPreviewUrl(null);
    }
  }

  async function analyzeScan() {
    if (!file) {
      setError(
        "Select a CT image before analysis."
      );
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    if (gradcamUrl) {
      URL.revokeObjectURL(gradcamUrl);
      setGradcamUrl(null);
    }

    try {
      // ----------------------------
      // Prediction
      // ----------------------------

      const predictionForm =
        new FormData();

      predictionForm.append(
        "file",
        file
      );

      const predictionResponse =
        await fetch(
          `${API_URL}/predict`,
          {
            method: "POST",
            body: predictionForm,
          }
        );

      if (!predictionResponse.ok) {
        const message =
          await predictionResponse.text();

        throw new Error(
          `Prediction failed: ${message}`
        );
      }

      const predictionData =
        await predictionResponse.json();

      setResult(predictionData);

      // ----------------------------
      // Grad-CAM
      // ----------------------------

      const explanationForm =
        new FormData();

      explanationForm.append(
        "file",
        file
      );

      const explanationResponse =
        await fetch(
          `${API_URL}/explain`,
          {
            method: "POST",
            body: explanationForm,
          }
        );

      if (!explanationResponse.ok) {
        const message =
          await explanationResponse.text();

        throw new Error(
          `Explanation failed: ${message}`
        );
      }

      const imageBlob =
        await explanationResponse.blob();

      const explanationUrl =
        URL.createObjectURL(imageBlob);

      setGradcamUrl(
        explanationUrl
      );
    } catch (err) {
      console.error(err);

      setError(
        err.message ||
        "Could not analyse the image."
      );
    } finally {
      setLoading(false);
    }
  }

  function formatProbability(value) {
    return `${(
      Number(value || 0) * 100
    ).toFixed(1)}%`;
  }

  return (
    <div className="app">
      <header className="topbar">
        <div>
          <h1>LungCare</h1>
          <p>
            AI-assisted lung CT image analysis
          </p>
        </div>

        <div
          className={`status ${apiStatus}`}
        >
          API: {apiStatus}
        </div>
      </header>

      <main className="container">
        <section className="card upload-card">
          <h2>CT Image Analysis</h2>

          <p className="muted">
            Upload a lung CT image for
            three-class classification and
            Grad-CAM explanation.
          </p>

          <label className="upload-box">
            <input
              type="file"
              accept=".png,.jpg,.jpeg,.tif,.tiff,.dcm"
              onChange={handleFileChange}
            />

            <span>
              {file
                ? file.name
                : "Choose CT image"}
            </span>
          </label>

          {previewUrl && (
            <div className="preview-container">
              <img
                src={previewUrl}
                alt="Selected CT"
                className="scan-image"
              />
            </div>
          )}

          {file && !previewUrl && (
            <p className="file-info">
              Selected: {file.name}
            </p>
          )}

          <button
            className="primary-button"
            onClick={analyzeScan}
            disabled={!file || loading}
          >
            {loading
              ? "Analysing..."
              : "Analyse Scan"}
          </button>

          {error && (
            <div className="error">
              {error}
            </div>
          )}
        </section>

        {result && (
          <section className="results-grid">
            <div className="card">
              <div className="result-header">
                <div>
                  <p className="label">
                    Prediction
                  </p>

                  <h2
                    className={`prediction ${result.prediction}`}
                  >
                    {result.prediction}
                  </h2>
                </div>

                <div>
                  <p className="label">
                    Calibrated Confidence
                  </p>

                  <div className="confidence">
                    {formatProbability(
                      result.confidence
                    )}
                  </div>
                </div>
              </div>

              <div className="probabilities">
                {[
                  "benign",
                  "malignant",
                  "normal",
                ].map((className) => {
                  const value =
                    result.probabilities?.[
                      className
                    ] || 0;

                  return (
                    <div
                      className="probability"
                      key={className}
                    >
                      <div className="probability-header">
                        <span>
                          {className}
                        </span>

                        <span>
                          {formatProbability(
                            value
                          )}
                        </span>
                      </div>

                      <div className="bar">
                        <div
                          className="bar-fill"
                          style={{
                            width:
                              formatProbability(
                                value
                              ),
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="review-box">
                <strong>
                  {result.review_flag}
                </strong>

                <p>
                  {result.recommendation}
                </p>
              </div>

              <p className="inference-time">
                Inference time:{" "}
                {result.inference_time_ms} ms
              </p>
            </div>

            <div className="card">
              <h2>Grad-CAM Explanation</h2>

              <p className="muted">
                Highlighted regions indicate image
                areas that influenced the model's
                prediction. They do not by
                themselves identify pathology.
              </p>

              {gradcamUrl ? (
                <img
                  src={gradcamUrl}
                  alt="Grad-CAM explanation"
                  className="scan-image"
                />
              ) : (
                <div className="loading-box">
                  Generating explanation...
                </div>
              )}
            </div>
          </section>
        )}

        <section className="disclaimer">
          <strong>
            Research / Decision-Support Prototype
          </strong>

          <p>
            LungCare model outputs are not
            standalone diagnoses. Imaging findings
            require interpretation by appropriately
            qualified healthcare professionals and
            consideration of the complete imaging
            study and clinical context.
          </p>
        </section>
      </main>
    </div>
  );
}

export default App;