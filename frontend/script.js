
/*
==========================================
AI-BASED CRITICAL INFRASTRUCTURE
CYBERSECURITY ASSISTANT
==========================================
*/

/* ==========================================
   BACKEND
========================================== */

const API_URL = "http://127.0.0.1:8000";

/* ==========================================
   HTML ELEMENTS
========================================== */

const csvFile = document.getElementById("csvFile");
const analyzeBtn = document.getElementById("analyzeBtn");
const statusDiv = document.getElementById("status");
const resultsSection = document.getElementById("resultsSection");

const selectedModel = document.getElementById("selectedModel");
const topsisScore = document.getElementById("topsisScore");
const prediction = document.getElementById("prediction");
const severity = document.getElementById("severity");
const probability = document.getElementById("probability");

const metricsBody = document.getElementById("metricsBody");
const topsisBody = document.getElementById("topsisBody");
const shapBody = document.getElementById("shapBody");
const recommendationsDiv = document.getElementById("recommendations");

/* ==========================================
   PAGE LOAD
========================================== */

console.log("Hydro Cybersecurity Assistant loaded.");
console.log("Backend API:", API_URL);

/* ==========================================
   ANALYZE BUTTON
========================================== */

analyzeBtn.addEventListener("click", analyzeCSV);

/* ==========================================
   FILE SELECTION
========================================== */

csvFile.addEventListener("change", function () {
    const file = csvFile.files[0];

    if (file) {
        statusDiv.textContent = `Selected file: ${file.name}`;
        statusDiv.className = "";
    }
});

/* ==========================================
   ANALYZE CSV
========================================== */

async function analyzeCSV() {
    const file = csvFile.files[0];

    /* FILE CHECK */

    if (!file) {
        statusDiv.textContent = "Please select a CSV file.";
        statusDiv.className = "error";
        return;
    }

    if (!file.name.toLowerCase().endsWith(".csv")) {
        statusDiv.textContent = "Only CSV files are supported.";
        statusDiv.className = "error";
        return;
    }

    /* PREPARE REQUEST */

    const formData = new FormData();
    formData.append("file", file);

    /* UI STATE */

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing...";

    statusDiv.textContent =
        "Uploading dataset and running all four LSTM models...";
    statusDiv.className = "loading";

    resultsSection.style.display = "none";

    console.log("Starting analysis for:", file.name);

    try {
        /* API REQUEST */

        const response = await fetch(`${API_URL}/analyze-csv`, {
            method: "POST",
            body: formData
        });

        console.log("Response status:", response.status);

        /* RESPONSE */

        const text = await response.text();
        let data;

        try {
            data = JSON.parse(text);
        } catch (error) {
            console.error("Invalid JSON:", text);
            throw new Error("Backend returned an invalid response.");
        }

        console.log("Backend data:", data);

        /* HTTP ERROR */

        if (!response.ok) {
            throw new Error(
                data.detail ||
                data.message ||
                `HTTP Error ${response.status}`
            );
        }

        /* API ERROR */

        if (data.status && data.status !== "success") {
            throw new Error(
                data.detail ||
                data.message ||
                "Analysis failed."
            );
        }

        /* DISPLAY RESULTS */

        displayResults(data);

        statusDiv.textContent = "Analysis completed successfully.";
        statusDiv.className = "success";

    } catch (error) {
        console.error("Analysis failed:", error);

        statusDiv.textContent = `Error: ${error.message}`;
        statusDiv.className = "error";

    } finally {
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = "Analyze CSV";
    }
}

/* ==========================================
   DISPLAY RESULTS
========================================== */

function displayResults(data) {
    resultsSection.style.display = "block";

    /* SUMMARY */

    selectedModel.textContent = data.selected_model ?? "-";
    topsisScore.textContent = formatNumber(data.topsis_score, 4);

    /* PREDICTION */

    if (String(data.prediction) === "1") {
        prediction.textContent = "Cyberattack Detected";
    } else if (String(data.prediction) === "0") {
        prediction.textContent = "Normal";
    } else {
        prediction.textContent = data.prediction ?? "-";
    }

    /* SEVERITY */

    severity.textContent = data.severity ?? "-";

    /* PROBABILITY */

    probability.textContent = formatPercentage(data.probability);

    /* MODEL METRICS */

    renderMetrics(data.metrics);

    /* TOPSIS */

    renderTOPSIS(data.topsis_ranking);

    /* SHAP */

    renderSHAP(data.shap_features);

    /* RAG */

    renderRecommendations(data.recommendations);
}

/* ==========================================
   MODEL METRICS
========================================== */

function renderMetrics(metrics) {
    metricsBody.innerHTML = "";

    if (!Array.isArray(metrics) || metrics.length === 0) {
        metricsBody.innerHTML = `
            <tr>
                <td colspan="8">No metric results available.</td>
            </tr>
        `;
        return;
    }

    metrics.forEach(function (row) {
        const tr = document.createElement("tr");

        const model = getValue(row, [
            "Model", "model", "model_name", "Model Name",
            "architecture", "name"
        ]);

        const accuracy = getValue(row, ["Accuracy", "accuracy"]);
        const precision = getValue(row, ["Precision", "precision"]);
        const recall = getValue(row, ["Recall", "recall"]);

        const f1 = getValue(row, [
            "F1", "f1", "F1 Score", "f1_score", "F1_Score"
        ]);

        const specificity = getValue(row, [
            "Specificity", "specificity"
        ]);

        const mcc = getValue(row, ["MCC", "mcc"]);

        const rocAuc = getValue(row, [
            "ROC-AUC", "ROC_AUC", "roc_auc", "ROC AUC", "auc"
        ]);

        tr.innerHTML = `
            <td><strong>${safe(model)}</strong></td>
            <td>${formatMetric(accuracy)}</td>
            <td>${formatMetric(precision)}</td>
            <td>${formatMetric(recall)}</td>
            <td>${formatMetric(f1)}</td>
            <td>${formatMetric(specificity)}</td>
            <td>${formatDecimal(mcc)}</td>
            <td>${formatDecimal(rocAuc)}</td>
        `;

        metricsBody.appendChild(tr);
    });
}

/* ==========================================
   TOPSIS
========================================== */

function renderTOPSIS(ranking) {
    topsisBody.innerHTML = "";

    if (!Array.isArray(ranking) || ranking.length === 0) {
        topsisBody.innerHTML = `
            <tr>
                <td colspan="3">No TOPSIS ranking available.</td>
            </tr>
        `;
        return;
    }

    ranking.forEach(function (row, index) {
        const tr = document.createElement("tr");

        const rank = getValue(row, [
            "rank", "Rank", "position"
        ]) ?? index + 1;

        const model = getValue(row, [
            "model", "Model", "model_name", "Model Name",
            "architecture", "name"
        ]);

        const score = getValue(row, [
            "score", "Score", "topsis_score", "TOPSIS Score",
            "TOPSIS_Score", "topsis"
        ]);

        tr.innerHTML = `
            <td>${safe(rank)}</td>
            <td><strong>${safe(model)}</strong></td>
            <td>${formatNumber(score, 6)}</td>
        `;

        topsisBody.appendChild(tr);
    });
}

/* ==========================================
   SHAP
========================================== */

function renderSHAP(features) {
    shapBody.innerHTML = "";

    if (!Array.isArray(features) || features.length === 0) {
        shapBody.innerHTML = `
            <tr>
                <td colspan="4">No SHAP results available.</td>
            </tr>
        `;
        return;
    }

    features.slice(0, 20).forEach(function (row, index) {
        const tr = document.createElement("tr");

        const rank = getValue(row, [
            "rank", "Rank"
        ]) ?? index + 1;

        const feature = getValue(row, [
            "feature", "Feature", "feature_name",
            "Feature Name", "name"
        ]);

        const meanAbsShap = getValue(row, [
            "mean_abs_shap", "Mean Absolute SHAP",
            "mean_absolute_shap", "mean_abs_value", "abs_shap"
        ]);

        const meanShap = getValue(row, [
            "mean_shap", "Mean SHAP", "mean_value", "shap_value"
        ]);

        tr.innerHTML = `
            <td>${safe(rank)}</td>
            <td>${safe(feature)}</td>
            <td>${formatNumber(meanAbsShap, 6)}</td>
            <td>${formatNumber(meanShap, 6)}</td>
        `;

        shapBody.appendChild(tr);
    });
}

/* ==========================================
   RAG RECOMMENDATIONS
========================================== */

function renderRecommendations(recommendations) {
    recommendationsDiv.innerHTML = "";

    if (!Array.isArray(recommendations) || recommendations.length === 0) {
        recommendationsDiv.innerHTML = `
            <p class="empty-message">No recommendations available.</p>
        `;
        return;
    }

    recommendations.forEach(function (item, index) {
        /* STRING RESPONSE */

        if (typeof item === "string") {
            const div = document.createElement("div");
            div.className = "recommendation medium";

            div.innerHTML = `
                <strong>${index + 1}.</strong>
                <p>${safe(item)}</p>
            `;

            recommendationsDiv.appendChild(div);
            return;
        }

        /* OBJECT RESPONSE */

        const itemSeverity = getValue(item, [
            "severity", "Severity"
        ]) || "Medium";

        const recommendation = getValue(item, [
            "recommendation", "Recommendation",
            "description", "Description", "action",
            "Action", "message", "Message"
        ]) || "";

        const div = document.createElement("div");

        div.className = `recommendation ${String(itemSeverity).toLowerCase()}`;

        div.innerHTML = `
            <strong>${index + 1}. ${safe(itemSeverity)}</strong>
            <p>${safe(recommendation)}</p>
        `;

        recommendationsDiv.appendChild(div);
    });
}

/* ==========================================
   GET OBJECT VALUE
========================================== */

function getValue(object, keys) {
    if (object === null || object === undefined) {
        return null;
    }

    /* EXACT KEY COMPARISON */

    for (const key of keys) {
        if (Object.prototype.hasOwnProperty.call(object, key)) {
            return object[key];
        }
    }

    /* NORMALIZED KEY COMPARISON */

    const normalize = function (value) {
        return String(value).toLowerCase().replace(/[\s_-]/g, "");
    };

    const objectKeys = Object.keys(object);

    for (const requestedKey of keys) {
        const normalizedRequested = normalize(requestedKey);

        for (const actualKey of objectKeys) {
            if (normalize(actualKey) === normalizedRequested) {
                return object[actualKey];
            }
        }
    }

    return null;
}

/* ==========================================
   METRIC FORMAT
========================================== */

function formatMetric(value) {
    if (value === null || value === undefined || value === "") {
        return "-";
    }

    const number = Number(value);

    if (!Number.isFinite(number)) {
        return "-";
    }

    return (number * 100).toFixed(2) + "%";
}

/* ==========================================
   DECIMAL FORMAT
========================================== */

function formatDecimal(value) {
    if (value === null || value === undefined || value === "") {
        return "-";
    }

    const number = Number(value);

    if (!Number.isFinite(number)) {
        return "-";
    }

    return number.toFixed(4);
}

/* ==========================================
   NUMBER FORMAT
========================================== */

function formatNumber(value, decimals = 4) {
    if (value === null || value === undefined || value === "") {
        return "-";
    }

    const number = Number(value);

    if (!Number.isFinite(number)) {
        return "-";
    }

    return number.toFixed(decimals);
}

/* ==========================================
   PROBABILITY FORMAT
========================================== */

function formatPercentage(value) {
    if (value === null || value === undefined || value === "") {
        return "-";
    }

    const number = Number(value);

    if (!Number.isFinite(number)) {
        return "-";
    }

    /*
    Backend probability is in decimal form.

    Example:
    0.000006580246

    Converted to percentage:
    0.000658%

    Displayed with 4 decimal places:
    0.0007%
    */

    return (number * 100).toFixed(4) + "%";
}

/* ==========================================
   HTML SAFETY
========================================== */

function safe(value) {
    if (value === null || value === undefined || value === "") {
        return "-";
    }

    return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}
