# Predictive Thermal ML

A machine learning project to model **CPU thermal behavior** from HWiNFO sensor logs.

This project solves two problems:

1. **Classification**: Predict whether the CPU will enter **thermal throttling**  
2. **Regression**: Predict **CPU Package Temperature (°C)** as a continuous value

The focus is on **time-aware modeling** of a noisy, partially observable physical system.

---

## 1. Project Goals

- Learn thermal behavior from multi-sensor telemetry:
  - Temperatures, power, clocks, voltages
  - CPU usage and utility
  - GPU activity
  - Platform and storage sensors
  - Workload context
- Build:
  - A **binary classifier** for thermal throttling
  - A **regression model** for CPU temperature
- Show why **temporal features** are essential for thermal prediction

---

## 2. Data Source

- Logs exported from **HWiNFO**
- Multiple workloads:
  - Idle
  - Light
  - Heavy
- Each CSV contains hundreds of sensor columns
- Data issues handled:
  - Encoding problems
  - Malformed rows
  - Extra columns
  - Schema mismatches across logs

After cleaning and alignment, all datasets were merged into a single, consistent dataset.

---

## 3. Feature Engineering

### 3.1 Base Features

- Temperatures
- Power metrics
- Clocks and effective clocks
- CPU usage and utility
- GPU metrics
- Platform sensors
- Memory and storage activity
- Workload level

Leakage and outcome flags (throttling flags, limit reasons, etc.) were removed from inputs.

---

### 3.2 Temporal Features (Key Contribution)

To model thermal dynamics, the following features were added for multiple drivers:

- **Time lags**:  
  - lag1, lag2, lag3, lag5, lag10, lag20
- **Rolling averages**:  
  - roll3, roll5, roll10, roll20, roll50
- **Trend features**:  
  - First-order differences (direction of change)

This converts the dataset from a static snapshot into a **time-aware representation** of the thermal system.

---

## 4. Models Used

### 4.1 Classification

- Model: **XGBoost Classifier**
- Target: `Core Thermal Throttling (avg) [Yes/No]`
- Notes:
  - Highly imbalanced dataset (very few throttling events)
  - Threshold tuning used to trade precision vs recall
  - Model provides probabilistic early-warning of throttling

---

### 4.2 Regression

- Model: **XGBoost Regressor**
- Target: `CPU Package [°C]`
- Uses:
  - Extended temporal features (lags, rolling windows, trends)
  - Multiple thermal drivers (CPU, GPU, power, clocks, usage, platform sensors)
- Hyperparameters (tuned):
  - max_depth = 6
  - min_child_weight = 3
  - learning_rate = 0.03
  - n_estimators = 1500

---

## 5. Final Results

### 5.1 Classification (Throttling)

The repository implements an XGBoost classifier for the throttling target and describes threshold tuning for the imbalanced positive class. However, this README does not currently publish the numerical test-set metrics, confusion matrix, positive-class prevalence, or selected threshold. Therefore, classifier performance cannot be independently assessed from this document, and no quantitative accuracy, ROC-AUC, or rare-class recall claim is made here. Publish those results with the evaluation split and threshold before describing the classifier as a validated early-warning system.

---

### 5.2 Regression (Temperature)

Final test performance:

- RMSE ≈ 1.53 °C  
- MAE ≈ 0.73 °C  
- R² ≈ 0.355  

Interpretation:

- Average error is **below 1°C**
- Large errors are controlled
- About **35% of variance** in temperature is explained by available sensor data

Progression of models:

- Snapshot features only: R² < 0 (model fails)
- Short temporal features: R² ≈ 0.20
- Extended temporal features + tuning: R² ≈ 0.355 (best model)

This shows that **temporal memory is essential** for thermal prediction.

---

## 6. Why R² Is Moderate (Not Very High)

The R² value is limited by the **nature of the system and data**, not just by the model.

Main reasons:

1. **Hidden and unobserved factors**
   - Fan control and firmware policies
   - Ambient temperature
   - Chassis heat dissipation
   - Cooling efficiency and thermal interface quality
   - Background OS activity

   These factors are not in the dataset, so part of the variance is inherently unexplainable.

2. **High sensor noise and system jitter**
   - Measurement noise and sampling errors
   - OS scheduling effects and background tasks
   - This creates a significant irreducible error floor.

3. **Thermal dynamics are non-linear and delayed**
   - Variable time constants
   - Non-smooth fan control behavior
   - Only approximated by lags, rolling windows, and trends

4. **R² vs absolute error**
   - The model achieves MAE below 1°C, which is practically very good
   - R² measures explained variance, not absolute error
   - In noisy, partially observable physical systems, moderate R² with low MAE is expected

Therefore, **R² ≈ 0.35 is a realistic and honest result** for this problem setting.

---

## 7. Conclusions

- Built:
  - A **classification model** for thermal throttling detection
  - A **time-aware regression model** for CPU temperature prediction
- Key findings:
  - Static snapshot models fail for thermal prediction
  - Temporal features dramatically improve performance
  - Sub-1°C average error is achievable with sensor data
  - Remaining variance is limited by noise and hidden system factors
- The project demonstrates that:
  - CPU thermal behavior is **partially predictable**
  - But remains a **noisy, partially observable physical system**
- Regression model: Finalized (Tuned XGBoost with temporal features)  
- Results: Stable, interpretable, and suitable for reporting

---

## Evidence boundaries and evaluation caveats

The documented regression metrics (MAE ≈ 0.73 °C, RMSE ≈ 1.53 °C, R² ≈ 0.355) apply to the recorded temperature-regression test split and feature pipeline. They do not establish that every thermal event or every machine is predictable to sub-1 °C accuracy. R² describes explained variance; MAE describes average absolute error. Both are needed to interpret this noisy, partially observed system.

The current README does not publish the numerical classification metrics, confusion matrix, positive-class prevalence, or the selected operating threshold for throttling detection. Therefore, claims such as high accuracy, stable ROC-AUC, or meaningful rare-class recall should not be treated as independently verifiable from this document. Publish those values together with the test split and threshold before making a quantitative classifier-performance claim.

Because telemetry is sequential, use a time-ordered or workload/session-separated evaluation where possible. A random row split can place highly correlated neighboring samples in both train and test sets and overstate generalization. Any lagged or rolling feature must be computed using past observations only; never allow future samples or target-derived throttling flags into the predictors. The model is a research prototype, not a safety controller.

---

## Visual workflow

```mermaid
flowchart TD
    A(["HWiNFO sensor logs"]) --> B["Parse and align CSV schemas"]
    B --> C["Clean malformed rows / encoding"]
    C --> D["Remove target-derived leakage flags"]
    D --> E["Build temporal features<br/>Lags · rolling means · trends"]
    E --> F{"Prediction task"}
    F -->|Classification| G["XGBoost classifier<br/>Thermal throttling"]
    F -->|Regression| H["XGBoost regressor<br/>CPU package temperature"]
    G --> I["Threshold and class-sensitive evaluation"]
    H --> J["MAE · RMSE · R² on test period"]
    I --> K(["Interpret early-warning performance"])
    J --> L(["Interpret temperature forecast error"])
    classDef data fill:#e8f1ff,stroke:#356ac3,color:#142b4d
    classDef prep fill:#f1eaff,stroke:#7952b3,color:#30204b
    classDef decision fill:#fff2d9,stroke:#b7791f,color:#4a3210
    classDef model fill:#dff3f2,stroke:#278b86,color:#153d3a
    classDef output fill:#e6f5ed,stroke:#27835a,color:#153d2b
    class A data
    class B,C,D,E prep
    class F decision
    class G,H model
    class I,J,K,L output
```

Temporal validation should separate time periods or workload sessions. The README publishes regression metrics but does not yet publish numeric throttling-classification metrics.
