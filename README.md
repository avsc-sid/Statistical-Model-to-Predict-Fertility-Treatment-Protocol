<h1 align="left">Shobhansiddhardh Alapati (avsc-sid)</h1>
<h2 align="left">Summer Project - Statistical Model to Predict Fertility Treatment Protocol<br>(using anonymized patient fertility treatment data)</h1>

---

## 1. Synopsis
Using anonymized dataset of 4,600 fertility-treatment patient records, I built an end-to-end predictive modeling pipeline in Python leveraging on libraries *'pandas and scikit-learn'*.

I first focused on a clinically meaningful question: given a new patient’s clinical profile, can a model recommend a likely treatment protocol? 

I implemented the full workflow—*data ingestion, categorical encoding, train/test splitting, Random Forest training, evaluation, and deployment-style serialization*—saving both the trained model and label encoders so predictions remain consistent across sessions. I then wrote an inference function that takes a patient’s age and diagnosis profile as inputs and returns a decoded, human-readable treatment protocol recommendation, allowing the model to behave like a real decision tool rather than a one-time experiment.

---

## 2. Methodology (end-to-end)
 - **Clean + standardize data columns** (dates, units, categories)
   - *Age: 21–55 sanity range, flag otherwise*
   - *AMH: ng/mL (or convert if pmol/L), clip extreme outliers for modeling*
   - *AFC: non-negative integer*
   - *FSH/LH/E2: non-negative; flag unit inconsistencies*
   - *Treatment Strategy: IUI or IVF*
   - *Oocytes retrieved / mature: 0 ≤ mature ≤ retrieved*
   - *Fertilized: ≤ mature (or ≤ inseminated)*
   - *Outcomes: map to standardized labels*
 - **Privacy-Safe Steps - Anonymize / De-identify** (remove names/IDs, shift dates, bucket ages)
   - *Drop: names, MRN, phone/email, exact address, clinician notes (unless needed)*
   - *Hash IDs to stable pseudonyms*
   - *Shift dates per-patient by a random offset (keeps intervals)*
 - **Handle missingness** (patterns, imputation options, “missing-not-at-random” flags)
 - **Create analysis-ready tables** (patients, clinicals, cycles, treatment, outcomes)
 - **Engineer features** (AMH/AFC buckets, stimulation response, patient monitoring)
 - **Define outcomes** (clinical pregnancy, ongoing pregnancy, live birth, miscarriage)
   - *Treatment_Protocol: multiclass classification (12 classes)*
   - *Medicine_Used*
 - **Quality checks** (duplicates, impossible values, cross-field consistency)
 - **Output:** clean CSV/Parquet + data dictionary + QC report (and optionally baseline descriptive stats)

---

## 3. Language & Tools
 - **Language - Primary Choice:** Python

 - **Why Python:**
   - *Rich ML Ecosystem: Scikit-learn, TensorFlow, PyTorch, XGBoost*
   - *Data Handling: Pandas for your CSV data*
   - *Medical ML Libraries (if needed): PyCaret, Medical ML tools*
   - *Visualization: Matplotlib, Seaborn for EDA*
   - *Deployment: Flask/FastAPI for API endpoints*

 - **Why RandomForestClassifier:** A random forest is a meta estimator that fits a number of decision tree classifiers on various sub-samples of the dataset and uses averaging to improve the predictive accuracy and control over-fitting

---

## 4. Alternate approaches for further development
 - **Multi-Task Learning Model**
   - *Since the prediction has multiple interrelated outcomes use Python with TensorFlow/PyTorch*

       model = MultiTaskModel(  inputs: [Age, Conditions, History],
       outputs: { 'protocol': categorical,  'medication': multi-label,  'pregnancy': binary,  'cycles': regression } )

 - **Ensemble of Classifiers**
   - *One model for treatment type (IUI/IVF)*
   - *Separate models for protocol selection within each type*
   - *Medication recommendation system*

---

***Note:*** *I am a high school senior doing a summer project - Code is not for professional use. Anyone curious on testing the model can use their own data or request the fertility clinic (owner of the patient data) for anonymized data.*


