python --version
// cài mt ảo
python -m venv .venv
// test giả lập
Test-Path .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

// kiểm tra thư viện
python -c "import pandas, sklearn, streamlit; print('OK')"
