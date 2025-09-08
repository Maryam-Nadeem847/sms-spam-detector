# SMS & Email Spam Detection using NLP + Machine Learning

Spam is one of the biggest challenges in communication, whether through **SMS** or **emails**.  
This project leverages **Natural Language Processing (NLP)** and **Machine Learning (ML)** to automatically classify messages as **Ham (legitimate)** or **Spam**.

## Project Workflow

1. **Data Understanding**
   - Loaded SMS Spam Collection dataset.
   - Target labels: `ham` (legit) and `spam`.

2. **Preprocessing (NLP Pipeline)**
   - Lowercasing text.
   - Removing special characters & punctuation.
   - Tokenization.
   - Stopword removal (NLTK).
   - Lemmatization.

3. **Feature Engineering**
   - Applied **Bag of Words (BoW)** as baseline.
   - Improved with **TF-IDF Vectorization**.
   - Tuned using `max_features=3000` for better balance between accuracy & generalization.

4. **Model Training**
   - Trained multiple ML algorithms:
     - Logistic Regression (LR)  
     - Support Vector Machine (SVM)  
     - Naive Bayes (NB)  
     - K-Nearest Neighbors (KNN)  
     - Decision Tree (DT)  
     - Random Forest (RF)  
     - XGBoost (XGB)  

5. **Evaluation**
   - Compared models using **Accuracy** & **Precision**.
   - **Naive Bayes** achieved:
     - **Accuracy ≈ 97.09%**
     - **Precision = 100%**
   - High precision means the model almost never marks a legitimate message as spam.

6. **Deployment**
   - Converted trained model into an **interactive Streamlit app**.  
   - Users can input SMS or email text and instantly check whether it is spam or not.  
   - Designed a clean, simple UI using Streamlit components.


## Results

| Algorithm | Accuracy | Precision |
|-----------|----------|-----------|
| Naive Bayes (NB) | **97.09%** | **100%** |
| Support Vector Machine (SVM) | 97.5% | 97.4% |
| Random Forest (RF) | 97.38% | 98.2% |
| KNN | 90.5% | 100% |
| Decision Tree (DT) | 93.0% | 83.0% |

**Chosen Model:** Naive Bayes – because of **100% Precision** (avoiding false positives is crucial).  

## Limitations
- The model is **not 100% perfect** (accuracy < 100%).  
- Some spam may still be missed or misclassified.  
- Performance depends on dataset quality & distribution.  
- For production use, periodic **retraining with new data** is recommended.  


## Streamlit App
- Built an interactive **Streamlit dashboard**.  
- Enter any SMS or Email → App predicts **Spam** or **Ham**.  
- UI designed with Streamlit components for better user experience.

Run locally:
```bash
streamlit run app.py
