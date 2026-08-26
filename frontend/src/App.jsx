import { useEffect, useState } from "react";
import "./index.css";

const API_URL =
  import.meta.env.VITE_API_URL ||
  "http://127.0.0.1:8000";

const CLASS_NAMES = [
  "benign",
  "malignant",
  "normal",
];

function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [gradcamUrl, setGradcamUrl] = useState(null);

  const [result, setResult] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);

  const [loading, setLoading] = useState(false);
  const [apiStatus, setApiStatus] = useState("checking");
  const [error, setError] = useState("");
  const [explanationAvailable, setExplanationAvailable] =
    useState(true);

  useEffect(() => {
    checkSystem();
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      if (gradcamUrl) URL.revokeObjectURL(gradcamUrl);
    };
  }, [previewUrl, gradcamUrl]);

  async function checkSystem() {
    try {
      const healthResponse = await fetch(
        `${API_URL}/health`
      );

      if (!healthResponse.ok) {
        throw new Error();
      }

      const health =
        await healthResponse.json();

      setApiStatus(
        health.status === "healthy"
          ? "healthy"
          : "degraded"
      );

      const modelResponse = await fetch(
        `${API_URL}/model/info`
      );

      if (modelResponse.ok) {
        const info =
          await modelResponse.json();

        setModelInfo(info);
      }
    } catch {
      setApiStatus("offline");
    }
  }

  function handleFileChange(event) {
    const selected =
      event.target.files?.[0];

    if (!selected) return;

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }

    if (gradcamUrl) {
      URL.revokeObjectURL(gradcamUrl);
    }

    setFile(selected);
    setResult(null);
    setGradcamUrl(null);
    setError("");

    const isDicom =
      selected.name
        .toLowerCase()
        .endsWith(".dcm");

    if (
      selected.type.startsWith("image/") &&
      !isDicom
    ) {
      setPreviewUrl(
        URL.createObjectURL(selected)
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
      // -----------------------
      // Prediction
      // -----------------------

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
        throw new Error(
          "Prediction request failed."
        );
      }

      const predictionData =
        await predictionResponse.json();

      setResult(predictionData);

      // -----------------------
      // Grad-CAM
      // -----------------------

      const explainForm =
        new FormData();

      explainForm.append(
        "file",
        file
      );

      try {
        const explainResponse =
          await fetch(
            `${API_URL}/explain`,
            {
              method: "POST",
              body: explainForm,
            }
          );

        if (explainResponse.ok) {
          const imageBlob =
            await explainResponse.blob();

          setGradcamUrl(
            URL.createObjectURL(
              imageBlob
            )
          );

          setExplanationAvailable(true);
        } else {
          setGradcamUrl(null);
          setExplanationAvailable(false);
        }
      } catch {
        setGradcamUrl(null);
        setExplanationAvailable(false);
      }
    } catch (err) {
      console.error(err);

      setError(
        err.message ||
        "Analysis failed."
      );
    } finally {
      setLoading(false);
    }
  }

  function resetAnalysis() {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }

    if (gradcamUrl) {
      URL.revokeObjectURL(gradcamUrl);
    }

    setFile(null);
    setPreviewUrl(null);
    setGradcamUrl(null);
    setResult(null);
    setError("");
  }

  function percentage(value) {
    return `${(
      Number(value || 0) * 100
    ).toFixed(1)}%`;
  }

  return (
    <div className="dashboard">
      {/* Sidebar */}

      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            LC
          </div>

          <div>
            <h2>LungCare</h2>
            <span>
              Imaging AI
            </span>
          </div>
        </div>

        <nav>
          <button className="nav-item active">
            Dashboard
          </button>

          <button
            className="nav-item"
            onClick={resetAnalysis}
          >
            New Analysis
          </button>

          <button className="nav-item">
            Model Information
          </button>
        </nav>

        <div className="sidebar-footer">
          <div className="prototype-badge">
            Research Prototype
          </div>

          <p>
            Not for standalone clinical
            diagnosis.
          </p>
        </div>
      </aside>

      {/* Main */}

      <div className="main-area">
        <header className="header">
          <div>
            <h1>
              CT Analysis Dashboard
            </h1>

            <p>
              AI-assisted lung CT image
              classification and
              explainability
            </p>
          </div>

          <div
            className={`api-status ${apiStatus}`}
          >
            <span className="status-dot" />

            API {apiStatus}
          </div>
        </header>

        <main className="content">
          {/* Upload */}

          <section className="panel upload-panel">
            <div className="section-heading">
              <div>
                <span className="eyebrow">
                  NEW ANALYSIS
                </span>

                <h2>
                  Upload CT Image
                </h2>
              </div>

              <span className="modality-badge">
                CT
              </span>
            </div>

            <label className="upload-zone">
              <input
                type="file"
                accept=".png,.jpg,.jpeg,.tif,.tiff,.dcm"
                onChange={handleFileChange}
              />

              <div className="upload-icon">
                +
              </div>

              <strong>
                {file
                  ? file.name
                  : "Select CT image"}
              </strong>

              <span>
                PNG, JPEG, TIFF or DICOM
              </span>
            </label>

            <button
              className="analyse-button"
              onClick={analyzeScan}
              disabled={!file || loading}
            >
              {loading
                ? "Running analysis..."
                : "Analyse Scan"}
            </button>

            {error && (
              <div className="error-box">
                {error}
              </div>
            )}
          </section>

          {/* Results */}

          {result && (
            <>
              <section className="summary-grid">
                <SummaryCard
                  label="Prediction"
                  value={
                    result.prediction
                  }
                  type={
                    result.prediction
                  }
                />

                <SummaryCard
                  label="Calibrated Confidence"
                  value={percentage(
                    result.confidence
                  )}
                />

                <SummaryCard
                  label="Review Status"
                  value={
                    result.review_flag
                      ?.replaceAll(
                        "_",
                        " "
                      )
                  }
                  type={
                    result.prediction
                  }
                />

                <SummaryCard
                  label="Inference Time"
                  value={`${result.inference_time_ms} ms`}
                />
              </section>

              {/* Images */}

              <section className="imaging-grid">
                <div className="panel image-panel">
                  <div className="panel-title">
                    <div>
                      <span className="eyebrow">
                        SOURCE
                      </span>

                      <h3>
                        Original CT
                      </h3>
                    </div>
                  </div>

                  {previewUrl ? (
                    <div className="image-frame">
                      <img
                        src={previewUrl}
                        alt="Original CT"
                      />
                    </div>
                  ) : (
                    <div className="dicom-placeholder">
                      DICOM preview
                      unavailable in browser
                    </div>
                  )}
                </div>

                <div className="panel image-panel">
                  <div className="panel-title">
                    <div>
                      <span className="eyebrow">
                        EXPLAINABILITY
                      </span>

                      <h3>
                        Grad-CAM
                      </h3>
                    </div>

                    <span className="ai-badge">
                      AI
                    </span>
                  </div>

                  {gradcamUrl ? (
                    <div className="image-frame">
                      <img
                        src={gradcamUrl}
                        alt="Grad-CAM explanation"
                      />
                    </div>
                  ) : explanationAvailable ? (
                    <div className="dicom-placeholder">
                      Generating explanation...
                    </div>
                  ) : (
                    <div className="dicom-placeholder">
                      <div>
                        <strong>
                          Explainability unavailable
                        </strong>

                        <p>
                          Grad-CAM is currently available
                          in the PyTorch research runtime
                          but not in the cloud ONNX runtime.
                        </p>
                      </div>
                    </div>
                  )}

                  <p className="explain-note">
                    Highlighted areas influenced
                    the model prediction and do
                    not independently identify
                    pathology.
                  </p>
                </div>
              </section>

              {/* Probability */}

              <section className="details-grid">
                <div className="panel">
                  <span className="eyebrow">
                    MODEL OUTPUT
                  </span>

                  <h3>
                    Class Probabilities
                  </h3>

                  <div className="probability-list">
                    {CLASS_NAMES.map(
                      (name) => {
                        const value =
                          result
                            .probabilities?.[
                          name
                          ] || 0;

                        return (
                          <div
                            className="probability-row"
                            key={name}
                          >
                            <div className="probability-label">
                              <span>
                                {name}
                              </span>

                              <strong>
                                {percentage(
                                  value
                                )}
                              </strong>
                            </div>

                            <div className="probability-track">
                              <div
                                className={`probability-fill ${name}`}
                                style={{
                                  width:
                                    percentage(
                                      value
                                    ),
                                }}
                              />
                            </div>
                          </div>
                        );
                      }
                    )}
                  </div>
                </div>

                <div className="panel review-panel">
                  <span className="eyebrow">
                    DECISION SUPPORT
                  </span>

                  <h3>
                    Review Recommendation
                  </h3>

                  <div
                    className={`review-status ${result.prediction}`}
                  >
                    {result.review_flag
                      ?.replaceAll(
                        "_",
                        " "
                      )}
                  </div>

                  <p>
                    {
                      result.recommendation
                    }
                  </p>

                  <div className="clinical-warning">
                    This result must be
                    interpreted with the
                    complete CT study and
                    appropriate clinical
                    information.
                  </div>
                </div>
              </section>
            </>
          )}

          {!result && (
            <section className="empty-state panel">
              <div className="empty-icon">
                CT
              </div>

              <h3>
                No analysis yet
              </h3>

              <p>
                Upload a CT image above to
                begin a LungCare analysis.
              </p>
            </section>
          )}

          {/* Model */}

          {modelInfo && (
            <section className="model-footer">
              <span>
                {modelInfo.model}
              </span>

              <span>
                {modelInfo.architecture}
              </span>

              <span>
                Temperature:{" "}
                {Number(
                  modelInfo.temperature
                ).toFixed(4)}
              </span>

              <span>
                {modelInfo.calibration_method}
              </span>
            </section>
          )}
        </main>
      </div>
    </div>
  );
}

function SummaryCard({
  label,
  value,
  type,
}) {
  return (
    <div className="summary-card">
      <span>
        {label}
      </span>

      <strong
        className={
          type
            ? `summary-value ${type}`
            : "summary-value"
        }
      >
        {value}
      </strong>
    </div>
  );
}

export default App;