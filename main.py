import os
import warnings

os.environ['PYTHONWARNINGS'] = 'ignore'
warnings.filterwarnings('ignore')

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title='Perceived Feeling of Safety Predictor',
    page_icon='🛡️',
    layout='wide',
)

MODEL_PATH = 'rus_rf_model.joblib'

# Map human-readable labels to SPSS numeric codes for Q21topiccrime
# (Adjust codes 1, 2, 3, 4 if your SPSS value labels use different numbers)
Q21_CODE_MAP = {
    'Property Crime': 1,
    'Violent Crime': 2,
    'Drugs / Substance Abuse': 3,
    'Other': 4,
}

CHOICE_FIELDS = {
    'K_MOTORIS': ['No', 'Yes'],
    'Q21topiccrime': list(Q21_CODE_MAP.keys()),
    'Q321Home': ['No', 'Yes'],
    'Q323Weapons': ['No', 'Yes'],
    'Q324PrivSecur': ['No', 'Yes'],
    'Q325SelfHelp': ['No', 'Yes'],
    'Q326Other': ['No', 'Yes'],
    'Female': ['No', 'Yes'],
    'Black_African': ['No', 'Yes'],
    'Coloured': ['No', 'Yes'],
    'White': ['No', 'Yes'],
    'PropertyCimes_People_from_this_area': ['No', 'Yes'],
    'PropertyCimes_People_from_other_areas_in_South_Africa': ['No', 'Yes'],
    'ViolentCrimes_People_from_this_area': ['No', 'Yes'],
    'ViolentCimes_People_from_other_areas_in_South_Africa': ['No', 'Yes'],
    'CrimeCause_Drugs_related_need': ['No', 'Yes'],
    'CrimeCause_Real_need_Food_Clothes_Accomodation': ['No', 'Yes'],
    'VehiclePhysicalProtection': ['No', 'Yes'],
}

BINARY_NUMERIC_COLS = [
    col for col, opts in CHOICE_FIELDS.items() if opts == ['No', 'Yes']
]

FRIENDLY_LABELS = {
    'age': 'Age (years)',
    'TOTNOPHH': 'Total number of people in household',
    'K_MOTORIS': 'Household motor vehicle ownership (K_MOTORIS)',
    'Q21topiccrime': 'Main crime concern / topic (Q21)',
    'Q321Home': 'Home security measures used (Q321)',
    'Q323Weapons': 'Weapons used for protection (Q323)',
    'Q324PrivSecur': 'Private security used (Q324)',
    'Q325SelfHelp': 'Self-help / community protection group (Q325)',
    'Q326Other': 'Other protection measure (Q326)',
    'Female': 'Female',
    'Black_African': 'Black African',
    'Coloured': 'Coloured',
    'White': 'White',
    'PropertyCimes_People_from_this_area': (
        'Property crimes committed by people from this area'
    ),
    'PropertyCimes_People_from_other_areas_in_South_Africa': (
        'Property crimes committed by people from other areas in South Africa'
    ),
    'ViolentCrimes_People_from_this_area': (
        'Violent crimes committed by people from this area'
    ),
    'ViolentCimes_People_from_other_areas_in_South_Africa': (
        'Violent crimes committed by people from other areas in South Africa'
    ),
    'CrimeCause_Drugs_related_need': 'Crime caused by drug-related need',
    'CrimeCause_Real_need_Food_Clothes_Accomodation': (
        'Crime caused by real need (food, clothes, accommodation)'
    ),
    'VehiclePhysicalProtection': 'Vehicle physical protection',
}

FEATURES = [
    'age',
    'TOTNOPHH',
    'K_MOTORIS',
    'Q21topiccrime',
    'Q321Home',
    'Q323Weapons',
    'Q324PrivSecur',
    'Q325SelfHelp',
    'Q326Other',
    'Female',
    'Black_African',
    'Coloured',
    'White',
    'PropertyCimes_People_from_this_area',
    'PropertyCimes_People_from_other_areas_in_South_Africa',
    'ViolentCrimes_People_from_this_area',
    'ViolentCimes_People_from_other_areas_in_South_Africa',
    'CrimeCause_Drugs_related_need',
    'CrimeCause_Real_need_Food_Clothes_Accomodation',
    'VehiclePhysicalProtection',
]


@st.cache_resource
def load_model_bundle(path):
  return joblib.load(path)


if not os.path.exists(MODEL_PATH):
  st.error(
      f"Model file '{MODEL_PATH}' was not found. Run `train_model.py` first to"
      ' generate it.'
  )
  st.stop()

bundle = load_model_bundle(MODEL_PATH)
pipeline = bundle['pipeline']
target_labels = bundle['target_labels']

# Inspect the trained ColumnTransformer to see which columns were fitted as numeric vs categorical
trained_num_cols = []
trained_cat_cols = []
prep_step = pipeline.named_steps.get('prep')
if prep_step is not None and hasattr(prep_step, 'transformers_'):
  for name, _, cols in prep_step.transformers_:
    if name == 'num':
      trained_num_cols = list(cols)
    elif name == 'cat':
      trained_cat_cols = list(cols)

st.title('🛡️ Perceived Feeling of Safety Predictor')
st.write(
    'Select your responses across the questions below to predict perceived'
    ' feeling of safety.'
)

with st.form('user_response_form'):
  col1, col2 = st.columns(2)
  user_responses = {}

  for idx, feat in enumerate(FEATURES):
    label = FRIENDLY_LABELS.get(feat, feat)
    target_col = col1 if idx < len(FEATURES) // 2 else col2

    with target_col:
      if feat == 'age':
        user_responses[feat] = st.number_input(
            label, min_value=10, max_value=110, value=30, step=1
        )
      elif feat == 'TOTNOPHH':
        user_responses[feat] = st.number_input(
            label, min_value=1, max_value=30, value=4, step=1
        )
      else:
        options = CHOICE_FIELDS.get(feat, ['No', 'Yes'])
        user_responses[feat] = st.selectbox(label, options=options, index=0)

  predict_clicked = st.form_submit_button(
      'Predict Feeling of Safety', type='primary'
  )

if predict_clicked:
  input_df = pd.DataFrame([user_responses])

  # Convert 'No'/'Yes' UI selections to 0/1 numeric values
  for col in BINARY_NUMERIC_COLS:
    if col in input_df.columns:
      input_df[col] = input_df[col].map({'No': 0, 'Yes': 1})

  # Convert Q21topiccrime label to numeric code if the model trained on it as numeric
  if 'Q21topiccrime' in trained_num_cols:
    input_df['Q21topiccrime'] = input_df['Q21topiccrime'].map(Q21_CODE_MAP)

  # Align column order with the fitted preprocessor
  if prep_step is not None and hasattr(prep_step, 'feature_names_in_'):
    input_df = input_df.reindex(columns=prep_step.feature_names_in_)

  # Enforce numeric dtype on all columns the model expects as numeric
  for col in trained_num_cols:
    if col in input_df.columns:
      input_df[col] = pd.to_numeric(input_df[col], errors='coerce')

  try:
    pred_idx = int(pipeline.predict(input_df)[0])
    probs = pipeline.predict_proba(input_df)[0]
  except Exception as e:
    st.error(f'Prediction failed: {e}')
    st.stop()

  predicted_label = (
      target_labels[pred_idx] if pred_idx < len(target_labels) else str(pred_idx)
  )
  confidence = float(np.max(probs)) * 100

  st.divider()
  m1, m2 = st.columns(2)
  m1.metric('Predicted Feeling of Safety', predicted_label)
  m2.metric('Model Confidence', f'{confidence:.1f}%')

  prob_table = pd.DataFrame({
      'Category': target_labels[: len(probs)],
      'Probability': probs,
  }).set_index('Category')
  st.subheader('Prediction Probabilities')
  st.bar_chart(prob_table)
