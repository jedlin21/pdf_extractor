## Setup

1. **Create virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure AWS credentials with Textract + Bedrock access** (choose one):
   ```bash
   # Option 1: AWS CLI
   aws configure
   
   # Option 2: Environment variables
   export AWS_ACCESS_KEY_ID=your_key
   export AWS_SECRET_ACCESS_KEY=your_secret
   ```
   
   **Note**: Your AWS account needs access to:
   - AWS Textract (for OCR)
   - AWS Bedrock with Claude 4 Sonnet (for AI extraction)

4. Create a new S3 bucket for temporary files `pdf_extractor_temp`

4.1 Create a new folder `temp` in the bucket

5. **Run the app:**
   ```bash
   streamlit run app.py
   ```

## How to use

0. **Optional** Modify `Data Elements` in `Configuration` section

1. **Upload a PDF** with form fields or clear text

2. **Click Extract Data** Uses Textract for OCR + Claude AI for intelligent extraction
