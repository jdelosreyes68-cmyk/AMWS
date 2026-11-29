import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                            balanced_accuracy_score, confusion_matrix, classification_report)
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier


def render(ctx):
    df = ctx['df']
    st.subheader('Future Conservation Participation Classification')
    if not ctx.get('q31'):
        st.warning('Q31 participation-likelihood target not detected.')
        return

    target_col = '_Participation Target'
    labeled = df[df[target_col].notna()].copy()
    st.metric('Records with target labels', len(labeled))
    candidates = [c for c in ctx.get('demographics', []) + ctx.get('likert_cols', [])
                 if c in labeled.columns and c != ctx['q31']]
    default_features = [c for c in candidates if c not in ctx.get('q26_30', [])]
    features = st.multiselect('Predictors (Q31 excluded; Q26–30 excluded by default)',
                              candidates, default=default_features)
    test_size = st.slider('Test set fraction', .15, .40, .25, .05)
    balance = st.checkbox('Use class balancing for Decision Tree and Random Forest', value=True,
                          help='Uses class_weight=balanced. It may improve minority-class detection but can also change precision and overall accuracy.')

    y = labeled[target_col]
    if len(labeled) < 20:
        st.warning('Small sample: performance estimates may be unstable.')
    if not features or y.nunique() < 2:
        st.info('Select predictors and ensure both target classes exist.')
        return
    if y.value_counts().min() < 2:
        st.warning('Each class needs at least two records for stratified splitting.')
        return

    X = labeled[features]
    stratify = y if y.value_counts().min() >= 2 else None
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=stratify)
    except ValueError as err:
        st.error(f'Unable to split data: {err}')
        return

    categorical = list(X.select_dtypes(include=['object', 'category', 'string']).columns)
    numeric = list(X.select_dtypes(exclude=['object', 'category', 'string']).columns)
    prep = ColumnTransformer([
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median'))]), numeric),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                          ('encoder', OneHotEncoder(handle_unknown='ignore'))]), categorical)
    ])
    weights = 'balanced' if balance else None
    models = {
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5, class_weight=weights),
        'Naive Bayes': GaussianNB(),
        'Random Forest': RandomForestClassifier(n_estimators=300, random_state=42, class_weight=weights)
    }
    baseline = DummyClassifier(strategy='most_frequent')
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)
    baseline_metrics = {
        'Accuracy': accuracy_score(y_test, baseline_pred),
        'Balanced accuracy': balanced_accuracy_score(y_test, baseline_pred),
        'Macro F1': f1_score(y_test, baseline_pred, average='macro', zero_division=0)
    }

    results, fitted = [], {}
    for name, estimator in models.items():
        try:
            pipeline = Pipeline([('prep', prep), ('model', estimator)])
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            fitted[name] = pipeline
            results.append({
                'Model': name,
                'Accuracy': accuracy_score(y_test, predictions),
                'Balanced accuracy': balanced_accuracy_score(y_test, predictions),
                'Macro F1': f1_score(y_test, predictions, average='macro', zero_division=0),
                'Precision (macro)': precision_score(y_test, predictions, average='macro', zero_division=0),
                'Recall (macro)': recall_score(y_test, predictions, average='macro', zero_division=0),
            })
        except Exception as error:
            st.error(f'{name} failed: {error}')

    if not results:
        st.error('No classifier completed successfully.')
        return

    st.markdown('### Model comparison')
    result_df = pd.DataFrame(results).set_index('Model')
    baseline_row = pd.DataFrame([baseline_metrics], index=['Majority-class baseline'])
    comparison = pd.concat([result_df[['Accuracy', 'Balanced accuracy', 'Macro F1']], baseline_row])
    st.dataframe(comparison.round(3), use_container_width=True)
    st.bar_chart(comparison[['Accuracy', 'Balanced accuracy', 'Macro F1']], color=['#174D38', '#5B9873', '#A3C6AE'])
    st.caption('The baseline predicts the most frequent training class for every test respondent. Compare balanced accuracy and macro F1 as well as accuracy.')

    inspect = st.selectbox('Inspect model', list(fitted), index=list(fitted).index('Random Forest') if 'Random Forest' in fitted else 0)
    selected_pipe = fitted[inspect]
    predicted = selected_pipe.predict(X_test)
    labels = list(selected_pipe.named_steps['model'].classes_)

    # Optional threshold tuning for binary classifier, without changing the held-out test split.
    threshold = None
    if len(labels) == 2 and hasattr(selected_pipe, 'predict_proba'):
        positive_label = st.selectbox('Threshold class (adjustable)', labels, index=labels.index('Unlikely / uncertain') if 'Unlikely / uncertain' in labels else 1)
        threshold = st.slider('Probability threshold', .10, .90, .50, .05,
                             help='Adjusts the selected class decision threshold on the held-out set for inspection. For final reporting, threshold selection should be done on validation data, not the test set.')
        probabilities = selected_pipe.predict_proba(X_test)
        positive_index = labels.index(positive_label)
        adjusted = []
        for row in probabilities:
            adjusted.append(positive_label if row[positive_index] >= threshold else labels[1-positive_index])
        predicted = adjusted

    cm = confusion_matrix(y_test, predicted, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels,
                ax=ax, cmap='Greens')
    ax.set_xlabel('Predicted class')
    ax.set_ylabel('Actual class')
    ax.set_title(f'{inspect} — Confusion Matrix')
    plt.xticks(rotation=20, ha='right')
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    report = classification_report(y_test, predicted, labels=labels, zero_division=0, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.markdown('### Per-class performance')
    st.dataframe(report_df.round(3), use_container_width=True)
    st.markdown('### Classification report')
    st.code(classification_report(y_test, predicted, labels=labels, zero_division=0))
