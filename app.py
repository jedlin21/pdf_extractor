import streamlit as st
import tempfile
import os
from textractor import Textractor
from textractor.data.constants import TextractFeatures
import pandas as pd
from langchain_aws import ChatBedrock
import textwrap

DATA_ELEMENTS = {
    "Customer Name": "Name of the customer, policyholder, or insured person. This could be a full name like 'John Smith' or 'Mary Johnson'.",
    "Policy Number": "Insurance policy number or certificate number. Usually alphanumeric like 'POL123456' or 'CERT-789012'.",
    "Claim Number": "Claim reference number or claim ID. Often starts with 'CLM' or similar prefix followed by numbers.",
    "Incident Date": "Date when the incident, accident, or loss occurred. Could be in various formats like DD/MM/YYYY or MM/DD/YYYY.",
    "Vehicle Registration": "Vehicle registration number, license plate, or number plate. Format varies by country/region.",
    "Contact Number": "Phone number, telephone number, or mobile number of the customer. Could include country code.",
    "Type of incident": "Type of incident: Accident, Theft, Break-in / Malicious damage, Fire."
}

def extract_data_from_pdf(file_path, data_elements):
    """Extract data from PDF using AWS Textract + Bedrock Claude"""
    try:
        textractor = Textractor(region_name="us-east-1")
        document = textractor.start_document_analysis(
            file_source=file_path,
            features=[TextractFeatures.FORMS],
            s3_upload_path="s3://pdf_extractor_temp/temp",
            save_image=False
        )
        
        extracted_text = document.text
        textract_key_value = document.key_values

        results = extract_with_bedrock_claude(extracted_text, textract_key_value, data_elements)
        
        return results, True, None
        
    except Exception as e:
        return {}, False, str(e)

def extract_with_bedrock_claude(text, textract_key_value, data_elements):
    """Use LangChain ChatBedrock to extract structured data from text"""
    import json
    
    llm = ChatBedrock(
        model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
        region_name="us-east-1",
        model_kwargs={"max_tokens": 8192}
    )
    
    elements_description = "\n".join([
        f"- {name}: {description}" 
        for name, description in data_elements.items()
    ])

    json_example = "\n".join([
        f"{name}: 'extracted value or 'Not Found'" 
        for name, _ in data_elements.items()
    ])

    prompt = textwrap.dedent(
        f"""You are an expert at extracting structured data from insurance documents. 

        Extract the following data elements from the provided document text:

        {elements_description}

        Document text:
        {text}

        Textract Key-Value Pairs extracted from the document by Textract:
        {textract_key_value}

        Please respond with ONLY a JSON object in this exact format:
        {{
            {json_example}
        }}

        Important:
        - If you cannot find a data element, use "Not Found" as the value
        - Extract the actual values, not field labels
        - Be precise and only extract what you're confident about
        - Return only the JSON, no other text
        - Use the Textract Key-Value Pairs as hints to extract the data
        """)

    response = llm.invoke(prompt)
    claude_response = response.content
    
    return json.loads(claude_response)


def main():
    st.set_page_config(page_title="PDF Data Extractor", page_icon="📄")
    
    st.title("📄 AI-Powered PDF Data Extractor")
    st.write("Upload a PDF form and extract key information using AWS Textract + Claude AI")
    
    if 'data_elements' not in st.session_state:
        st.session_state.data_elements = DATA_ELEMENTS.copy()
    
    st.header("🔧 Data Elements Configuration")
    st.write("Configure the data elements that will be extracted from your PDFs:")
    
    with st.expander("📝 Manage Data Elements", expanded=True):
        st.subheader("➕ Add New Data Element")
        col1, col2, col3 = st.columns([2, 3, 1])
        
        with col1:
            new_element_name = st.text_input("Element Name", key="new_element_name")
        with col2:
            new_element_desc = st.text_input("Description", key="new_element_desc")
        with col3:
            if st.button("Add", type="primary"):
                if new_element_name and new_element_desc:
                    st.session_state.data_elements[new_element_name] = new_element_desc
                    st.success(f"Added '{new_element_name}'")
                    st.rerun()
                else:
                    st.error("Please fill both fields")
        
        st.divider()
        
        st.subheader("✏️ Current Data Elements")
        
        elements_to_delete = []
        
        for i, (element_name, description) in enumerate(st.session_state.data_elements.items()):
            col1, col2, col3 = st.columns([2, 4, 1])
            
            with col1:
                st.text_input("Name", value=element_name, disabled=True, key=f"name_{i}")
            
            with col2:
                new_desc = st.text_input(
                    "Description", 
                    value=description, 
                    key=f"desc_{i}",
                    help=f"Edit description for {element_name}"
                )
                if new_desc != description:
                    st.session_state.data_elements[element_name] = new_desc
            
            with col3:
                if st.button("🗑️", key=f"delete_{i}", help=f"Delete {element_name}"):
                    elements_to_delete.append(element_name)
        
        for element_name in elements_to_delete:
            del st.session_state.data_elements[element_name]
            st.success(f"Deleted '{element_name}'")
            st.rerun()
        
        if st.button("🔄 Reset to Defaults"):
            st.session_state.data_elements = DATA_ELEMENTS.copy()
            st.success("Reset to default data elements")
            st.rerun()
    
    st.divider()
    
    st.header("📤 Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=['pdf'])
    
    if uploaded_file is not None:
        st.success(f"File uploaded: {uploaded_file.name}")
        
        if st.button("🤖 Extract Data with AI", type="primary"):
            with st.spinner("Extracting text with Textract and analyzing with Claude AI..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name
                
                try:
                    results, success, error = extract_data_from_pdf(tmp_file_path, st.session_state.data_elements)
                    
                    if success:
                        st.success("✅ Data extracted successfully!")
                        
                        st.subheader("📊 Extracted Data")
                        
                        data_for_table = []
                        for field, value in results.items():
                            data_for_table.append({
                                "Field": field,
                                "Value": value,
                                "Status": "✅ Found" if value != "Not Found" else "❌ Not Found"
                            })
                        
                        df = pd.DataFrame(data_for_table)
                        st.dataframe(df, use_container_width=True)
                        
                    else:
                        st.error(f"❌ Error extracting data: {error}")
                        st.info("Make sure your AWS credentials are configured correctly")
                
                finally:
                    if os.path.exists(tmp_file_path):
                        os.unlink(tmp_file_path)
    

if __name__ == "__main__":
    main()
