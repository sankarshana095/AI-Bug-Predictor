import streamlit as st
import pandas as pd
import joblib

from radon.complexity import cc_visit
from radon.metrics import h_visit
from radon.raw import analyze



st.set_page_config(
    page_title="AI Bug Predictor",
    layout="centered"
)



@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    cols = joblib.load("columns.pkl")
    return model, cols


model, columns = load_model()



def extract_metrics(file):

    
    code = file.read().decode("utf-8")

   
    raw = analyze(code)

    
    cc_blocks = cc_visit(code)

    avg_cc = sum(b.complexity for b in cc_blocks)/len(cc_blocks) if cc_blocks else 0
    branch_count = sum(b.complexity-1 for b in cc_blocks) if cc_blocks else 0

   
    hal = h_visit(code).total

    
    intelligence = hal.volume / hal.difficulty if hal.difficulty != 0 else 0


    
    data = {

    "Index": 0,

    "LOC_BLANK": raw.blank,
    "BRANCH_COUNT": branch_count,
    "LOC_CODE_AND_COMMENT": raw.sloc,
    "LOC_COMMENTS": raw.comments,

    "CYCLOMATIC_COMPLEXITY": avg_cc,
    "DESIGN_COMPLEXITY": avg_cc,
    "ESSENTIAL_COMPLEXITY": avg_cc,

    "LOC_EXECUTABLE": raw.lloc,
    "LOC_TOTAL": raw.loc,

    "HALSTEAD_CONTENT": intelligence,
    "HALSTEAD_DIFFICULTY": hal.difficulty,
    "HALSTEAD_EFFORT": hal.effort,
    "HALSTEAD_ERROR_EST": hal.bugs,
    "HALSTEAD_LENGTH": hal.length,
    "HALSTEAD_LEVEL": 1/hal.difficulty if hal.difficulty != 0 else 0,
    "HALSTEAD_PROG_TIME": hal.time,
    "HALSTEAD_VOLUME": hal.volume,

    "NUM_OPERANDS": hal.N2,
    "NUM_OPERATORS": hal.N1,
    "NUM_UNIQUE_OPERANDS": hal.h2,
    "NUM_UNIQUE_OPERATORS": hal.h1
}

    return data



st.title("AI Code Bug Risk Predictor")
st.write("Upload a Python file to analyze its bug risk using Machine Learning.")


st.markdown("---")



uploaded_file = st.file_uploader(
    "Upload Python File (.py)",
    type=["py"]
)



if uploaded_file is not None:

    st.success("File uploaded successfully!")

    if st.button("Analyze & Predict"):

        with st.spinner("Extracting metrics and analyzing code..."):

           
            metrics = extract_metrics(uploaded_file)

            
            input_df = pd.DataFrame([metrics])

            
            input_df = input_df[columns]


            st.subheader("Extracted Code Metrics")
            st.dataframe(input_df)


            
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0][1]

        
        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("High Risk: Buggy Code Detected!")
        else:
            st.success("Low Risk: Code Looks Safe!")

        st.write(f"Bug Probability: `{probability:.2f}`")

