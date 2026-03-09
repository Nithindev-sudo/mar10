import streamlit as st
import os
import io
import re
import PyPDF2
import docx
from docx import Document
import json
import markdown
from fpdf import FPDF
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# --- Page Configuxration ---
st.set_page_config(
    page_title="Solution Document Synthesizer",
    page_icon="📄",
    layout="wide" 
)

# --- Session State Initialization ---
if "generated_sd" not in st.session_state:
    st.session_state.generated_sd = ""

if "knowledge_base" not in st.session_state:
    if os.path.exists("knowledge_base.json"):
        with open("knowledge_base.json", "r", encoding="utf-8") as f:
            st.session_state.knowledge_base = json.load(f)
    else:
        st.session_state.knowledge_base = {} 

# NEW: States for the Missing Information flow
if "awaiting_missing_info" not in st.session_state:
    st.session_state.awaiting_missing_info = False

if "missing_info_report" not in st.session_state:
    st.session_state.missing_info_report = ""

if "cached_docs" not in st.session_state:
    st.session_state.cached_docs = {}

if "cr_conflict" not in st.session_state:
    st.session_state.cr_conflict = None

if "kb_edit_mode" not in st.session_state:
    st.session_state.kb_edit_mode = {}

if "active_view" not in st.session_state:
    st.session_state.active_view = "input"

# --- State Management Helpers ---
def clear_inputs():
    """Clears uploaded files, text inputs, and resets generation state."""
    # Added 'current_cr' to clear the text input state so the auto-increment fires on rerun
    keys_to_clear = ['reg_file', 'brd_file', 'add_file', 'current_cr', 'parent_cr']
    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]
            
    st.session_state.generated_sd = ""
    st.session_state.awaiting_missing_info = False
    st.session_state.missing_info_report = ""
    st.session_state.cached_docs = {}
    st.session_state.cr_conflict = None

# --- Groq & LLM Helper Functions ---
def check_document_relevance(content, doc_type, api_key):
    """Uses a smaller, faster model to validate if the document matches the expected type."""
    client = Groq(api_key=api_key)
    validation_prompt = f"""You are an expert document classifier. 
    Task: Determine if the provided text is a relevant '{doc_type}' document.
    - If it is relevant or contains elements of a {doc_type}, respond EXACTLY with the word: VALID
    - If it is completely irrelevant (e.g., a recipe, random code, a personal letter, unrelated topic), respond with: INVALID: [Brief 1-sentence reason]
    """
    
    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": validation_prompt},
                {"role": "user", "content": f"Document Text:\n{content[:4000]}"} 
            ],
            model="llama-3.1-8b-instant",
            temperature=0.0,
            max_tokens=60,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"INVALID: API Error during validation - {str(e)}"

def get_next_cr_number(kb):
    """Generates the next CR number (e.g., CR000001) based on existing KB entries."""
    if not kb:
        return "CR000001"
    
    max_num = 0
    for key in kb.keys():
        # Check if the key matches the "CR" + digits format
        if key.startswith("CR") and key[2:].isdigit():
            num = int(key[2:])
            if num > max_num:
                max_num = num
                
    next_num = max_num + 1
    return f"CR{next_num:06d}"

def check_missing_information(template_xml, reg_text, brd_text, api_key):
    """Checks if the inputs are missing mandatory sections required by the XML template."""
    client = Groq(api_key=api_key)
    prompt = f"""You are a precise business analyst.
    Task: Review the SD Template (XML) against the provided input documents.
    Identify if any specific sections required by the XML template are completely missing from the inputs.
    
    - If ALL necessary information to fill the template is present, respond EXACTLY with the word: NONE
    - If information is missing, provide a concise bulleted list of the missing details. Do not generate the SD.
    
    Template XML:
    {template_xml}
    
    Input Documents:
    [Regulatory]: {reg_text[:3000]}
    [BRD/URF]: {brd_text[:3000]}
    """
    
    try:
        response = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.1-8b-instant", # Fast model for quick comparison
            temperature=0.1,
            max_tokens=300,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return "NONE" # Fail open: if error occurs, bypass the missing info check

def get_groq_response(system_content, user_content, api_key):
    """Main function to generate the heavy synthesis document."""
    if not api_key:
        st.error("Please set your Groq API Key in the .env file.")
        return None
    
    client = Groq(api_key=api_key)
    try:
        full_history = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content} 
        ]
        chat_completion = client.chat.completions.create(
            messages=full_history,
            model="llama-3.3-70b-versatile",
            temperature=0.4, 
            max_tokens=4096, 
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        st.error(f"API Error: {str(e)}")
        return None

# --- File Processing Helpers ---
def extract_text_from_files(uploaded_files):
    """Extracts and concatenates text from a list of txt, pdf, or docx files."""
    if not uploaded_files:
        return ""
    
    # If a single file is passed by mistake, make it a list
    if not isinstance(uploaded_files, list):
        uploaded_files = [uploaded_files]
        
    combined_text = ""
    for uploaded_file in uploaded_files:
        file_extension = uploaded_file.name.split('.')[-1].lower()
        combined_text += f"\n\n--- Content from {uploaded_file.name} ---\n\n"
        
        try:
            if file_extension == 'txt':
                stringio = io.StringIO(uploaded_file.getvalue().decode("utf-8"))
                combined_text += stringio.read()
            elif file_extension == 'pdf':
                reader = PyPDF2.PdfReader(uploaded_file)
                text_blocks = [page.extract_text() for page in reader.pages if page.extract_text()]
                combined_text += "\n".join(text_blocks)
            elif file_extension == 'docx':
                doc = docx.Document(uploaded_file)
                combined_text += "\n".join([para.text for para in doc.paragraphs])
            else:
                st.error(f"Unsupported file type: {file_extension}")
        except Exception as e:
            st.error(f"Error reading {uploaded_file.name}: {e}")
            
    return combined_text.strip()

def load_template_xml(filepath="template.xml"):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        st.error(f"❌ Template file '{filepath}' not found.")
        return None
    except Exception as e:
        st.error(f"❌ Error reading template file: {e}")
        return None

def refine_solution_document(current_sd, edit_instruction, api_key):
    """Revises the existing SD based on user prompt instructions."""
    if not api_key:
        st.error("Please set your Groq API Key.")
        return None
        
    client = Groq(api_key=api_key)
    
    system_prompt = """You are an expert AI Solution Document Architect. 
    Your task is to revise the provided Solution Document based strictly on the user's instructions. 
    Maintain the professional tone, Markdown formatting, and overall structure unless instructed otherwise. 
    Return ONLY the revised document text. Do not include introductory or concluding remarks."""
    
    user_prompt = f"### CURRENT DOCUMENT:\n{current_sd}\n\n### REVISION INSTRUCTIONS:\n{edit_instruction}"
    
    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt} 
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.3, # Low temperature for precise editing
            max_tokens=4096,
        )
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"API Error during revision: {str(e)}")
        return None

def generate_pdf(md_text):
    html_text = markdown.markdown(md_text, extensions=['tables'])
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=11)
    try:
        pdf.write_html(html_text)
    except Exception as e:
        pdf.set_font("helvetica", size=11)
        pdf.multi_cell(0, 5, text=md_text)
    return bytes(pdf.output())

# --- SD Raw Format: Extract sections from generated SD and fill DOCX template ---
RAW_SD_TEMPLATE_PATH = "SD Raw Format.docx"
SD_SECTION_PATTERNS = [
    (r"cr\s*no|cr_no", "CR_No"),
    (r"^month$", "Month"),
    (r"^module$", "Module"),
    (r"^functionality$", "Functionality"),
    (r"brief\s*description", "Brief_Description"),
    (r"scope\s*of\s*change", "Section_1_1_Scope_of_Change"),
    (r"executive\s*summary", "Section_1_2_Executive_Summary"),
    (r"existing\s*functionality|process\s*flow", "Section_2_1_Existing_Functionality_with_Process_Flow"),
    (r"technical\s*feasibility", "Section_2_2_Technical_Feasibility_of_the_Proposed_Solution"),
    (r"proposed\s*solution|solution\s*details", "Section_2_3_Proposed_Solutions_Details"),
    (r"^assumptions$", "Section_2_4_Assumptions"),
    (r"log\s*writing|log\s*writing\s*in\s*db", "Section_2_5_Log_Writing_in_DB"),
    (r"limitation|limitations", "Section_2_6_Limitation"),
    (r"user\s*type|capability\s*specifications", "Section_2_7_User_Type_and_Capability_Specifications"),
    (r"maker\s*checker", "Section_2_8_Maker_Checker_Specifications"),
    (r"impact|dependencies", "Section_2_9_Impact_Dependencies_on_Other_Functionality"),
    (r"interface|integration\s*issues|parameter\s*changes", "Section_2_10_Interface_or_Integration_issues_due_to_Parameter_Changes"),
    (r"changes\s*in\s*parameters", "Section_2_11_Changes_in_Parameters_Table"),
    (r"data\s*migration", "Section_2_12_Data_Migration_Applicability"),
    (r"implementation\s*plan", "Section_2_13_Implementation_Plan"),
    (r"archival\s*policy", "Section_2_14_Archival_Policy_for_new_Tables_performance_Testing_Required"),
    (r"business\s*acceptance\s*scenario", "Section_2_15_Business_Acceptance_Scenario"),
    (r"^references$", "Section_2_16_References"),
]

def extract_sections_from_generated_sd(md_text):
    """Extract section content from generated SD markdown for template filling."""
    sections = {}
    parts = re.split(r"^(#{1,6}\s+.+)$", md_text, flags=re.MULTILINE)
    current_header = None
    current_content = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if re.match(r"^#{1,6}\s+", part):
            if current_header and current_content:
                content = "\n".join(current_content).strip()
                if content:
                    sections[current_header] = content
            current_header = None
            header_text = re.sub(r"^#{1,6}\s+", "", part).strip()
            header_clean = re.sub(r"[^\w\s]", "", header_text).lower()
            for pattern, key in SD_SECTION_PATTERNS:
                if re.search(pattern, header_clean, re.I):
                    current_header = key
                    break
            if not current_header and header_clean:
                current_header = "Section_" + re.sub(r"\s+", "_", header_clean)[:50]
            current_content = []
        else:
            current_content.append(part)
    if current_header and current_content:
        content = "\n".join(current_content).strip()
        if content:
            sections[current_header] = content

    extras = [
        (r"\*\*Module[:\s]*\*\*\s*(.+?)(?=\n\n|\n\*\*|$)", "Module"),
        (r"\*\*Functionality[:\s]*\*\*\s*(.+?)(?=\n\n|\n\*\*|$)", "Functionality"),
        (r"\*\*Brief Description[:\s]*\*\*\s*(.+?)(?=\n\n|\n\*\*|#|$)", "Brief_Description"),
        (r"\*\*CR No\.?[:\s]*\*\*\s*(\S+)", "CR_No"),
        (r"\*\*Month\.?[:\s]*\*\*\s*(\S+)", "Month"),
        (r"(?:^|\n)\s*Module[:\s]+([^\n*]+?)(?=\n\n|\n\*|\n[#A-Z]|$)", "Module"),
        (r"(?:^|\n)\s*Functionality[:\s]+([^\n*]+?)(?=\n\n|\n\*|\n[#A-Z]|$)", "Functionality"),
        (r"(?:^|\n)\s*Brief Description[:\s]+([^\n*]+?)(?=\n\n|\n\*|\n[#A-Z]|$)", "Brief_Description"),
        (r"(?:^|\n)\s*CR No\.?[:\s]+(\S+)", "CR_No"),
        (r"(?:^|\n)\s*Month\.?[:\s]+(\S+)", "Month"),
    ]
    for pattern, key in extras:
        if key in sections and sections[key]:
            continue
        m = re.search(pattern, md_text, re.DOTALL | re.I)
        if m:
            val = m.group(1).strip()
            if val and val not in ("Module", "Functionality", "Brief Description", "CR No", "Month"):
                sections[key] = val
    # Fallback extraction from any simple "Field | Value" markdown rows
    for m in re.finditer(r"\|\s*Module\s*\|\s*([^|]+)\s*\|", md_text, re.I):
        if "Module" not in sections or not sections["Module"]:
            sections["Module"] = m.group(1).strip()
    for m in re.finditer(r"\|\s*Functionality\s*\|\s*([^|]+)\s*\|", md_text, re.I):
        if "Functionality" not in sections or not sections["Functionality"]:
            sections["Functionality"] = m.group(1).strip()
    for m in re.finditer(r"\|\s*Brief Description\s*\|\s*([^|]+)\s*\|", md_text, re.I):
        if "Brief_Description" not in sections or not sections["Brief_Description"]:
            sections["Brief_Description"] = m.group(1).strip()

    # New: extract values from the Overview Table
    # Expected pattern:
    # | Module | Functionality | Brief Description |
    # |-------|--------------|-------------------|
    # | NDVP  | CBS          | <text>            |
    overview_match = re.search(
        r"\|\s*Module\s*\|\s*Functionality\s*\|\s*Brief\s+Description\s*\|\s*\n"
        r"\|\s*-+\s*\|\s*-+\s*\|\s*-+\s*\|\s*\n"
        r"\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*(.+?)\s*\|",
        md_text,
        re.IGNORECASE,
    )
    if overview_match:
        module_val = overview_match.group(1).strip()
        func_val = overview_match.group(2).strip()
        brief_val = overview_match.group(3).strip()
        # Always prefer values from the Overview Table, since it is the
        # canonical source for these three fields.
        if module_val:
            sections["Module"] = module_val
        if func_val:
            sections["Functionality"] = func_val
        if brief_val:
            sections["Brief_Description"] = brief_val

    sections["Generated_SD"] = md_text
    all_keys = [
        "CR_No", "Month", "Module", "Functionality", "Brief_Description",
        "Section_1_1_Scope_of_Change", "Section_1_2_Executive_Summary",
        "Section_2_1_Existing_Functionality_with_Process_Flow",
        "Section_2_2_Technical_Feasibility_of_the_Proposed_Solution",
        "Section_2_3_Proposed_Solutions_Details", "Section_2_4_Assumptions",
        "Section_2_5_Log_Writing_in_DB", "Section_2_6_Limitation",
        "Section_2_7_User_Type_and_Capability_Specifications",
        "Section_2_8_Maker_Checker_Specifications",
        "Section_2_9_Impact_Dependencies_on_Other_Functionality",
        "Section_2_10_Interface_or_Integration_issues_due_to_Parameter_Changes",
        "Section_2_11_Changes_in_Parameters_Table",
        "Section_2_12_Data_Migration_Applicability",
        "Section_2_13_Implementation_Plan",
        "Section_2_14_Archival_Policy_for_new_Tables_performance_Testing_Required",
        "Section_2_15_Business_Acceptance_Scenario", "Section_2_16_References",
        "Generated_SD",
    ]
    for k in all_keys:
        if k not in sections:
            sections[k] = ""
    return sections

# Map SD Raw Format heading text (or partial match) to section key
DOC_HEADING_TO_SECTION = {
    "Module": "Module",
    "Functionality": "Functionality",
    "Brief Description": "Brief_Description",
    "CR No.": "CR_No",
    "CR No": "CR_No",
    "Month.": "Month",
    "Month": "Month",
    "Scope of Change": "Section_1_1_Scope_of_Change",
    "Executive Summary": "Section_1_2_Executive_Summary",
    "Existing Functionality with Process Flow": "Section_2_1_Existing_Functionality_with_Process_Flow",
    "Technical Feasibility of the Proposed Solution": "Section_2_2_Technical_Feasibility_of_the_Proposed_Solution",
    "Proposed Solutions Details": "Section_2_3_Proposed_Solutions_Details",
    "Assumptions": "Section_2_4_Assumptions",
    "Log Writing in DB": "Section_2_5_Log_Writing_in_DB",
    "Limitation": "Section_2_6_Limitation",
    "Limitations": "Section_2_6_Limitation",
    "User Type and Capability Specifications": "Section_2_7_User_Type_and_Capability_Specifications",
    "Maker Checker Specifications": "Section_2_8_Maker_Checker_Specifications",
    "Impact / Dependencies on Other Functionality": "Section_2_9_Impact_Dependencies_on_Other_Functionality",
    "Impact/Dependencies on Other Functionality": "Section_2_9_Impact_Dependencies_on_Other_Functionality",
    "Changes in Parameters": "Section_2_11_Changes_in_Parameters_Table",
    "Interface or Integration issues due to Parameter Changes": "Section_2_10_Interface_or_Integration_issues_due_to_Parameter_Changes",
    "Data Migration Applicability": "Section_2_12_Data_Migration_Applicability",
    "Implementation Plan": "Section_2_13_Implementation_Plan",
    "Archival Policy for new Tables": "Section_2_14_Archival_Policy_for_new_Tables_performance_Testing_Required",
    "Archival policy for new tables": "Section_2_14_Archival_Policy_for_new_Tables_performance_Testing_Required",
    "Business Acceptance Scenario": "Section_2_15_Business_Acceptance_Scenario",
    "Business acceptance scenario": "Section_2_15_Business_Acceptance_Scenario",
    "References": "Section_2_16_References",
}

def create_filled_sd_docx(generated_sd):
    """Copy SD Raw Format.docx, fill section content after each heading, return DOCX bytes."""
    try:
        if not os.path.exists(RAW_SD_TEMPLATE_PATH):
            return None
        sections = extract_sections_from_generated_sd(generated_sd)
        # Pre-parse parameter table (ED1P / ED2P / ED3P / Error Message / OfficeDB)
        param_section = sections.get("Section_2_11_Changes_in_Parameters_Table", "")
        param_values = {}
        if param_section:
            # Expect rows like: | ED1P | Required | Required |
            for m in re.finditer(
                r"\|\s*(ED1P|ED2P|ED3P|Error Message|OfficeDB)\s*\|\s*(Required|Not Required)\s*\|\s*(Required|Not Required)\s*\|",
                param_section,
                re.IGNORECASE,
            ):
                p_type = m.group(1).strip()
                when_raw = m.group(2).strip().lower()
                desc_raw = m.group(3).strip().lower()
                when_val = "Required" if when_raw.startswith("required") else "Not Required"
                desc_val = "Required" if desc_raw.startswith("required") else "Not Required"
                param_values[p_type.lower()] = (when_val, desc_val)
        doc = Document(RAW_SD_TEMPLATE_PATH)
        paras = list(doc.paragraphs)
        i = 0
        while i < len(paras):
            p = paras[i]
            text = p.text.strip()
            for heading, key in DOC_HEADING_TO_SECTION.items():
                if heading in text and key in sections and sections[key]:
                    # For "Changes in Parameters", we do not want to paste the raw markdown
                    # table text into the document; instead, we only update the existing
                    # parameter table cells below using `param_values`.
                    if key == "Section_2_11_Changes_in_Parameters_Table":
                        break
                    content = sections[key]
                    ni = i + 1
                    if (text in ("CR No.", "CR No", "Month.", "Month") and 
                        key in ("CR_No", "Month")):
                        p.add_run("  " + content)
                    elif ni < len(paras) and not paras[ni].text.strip():
                        paras[ni].clear()
                        paras[ni].add_run(content)
                        i = ni
                    break
            i += 1
        for table in doc.tables:
            for row in table.rows:
                cells = row.cells
                for ci, cell in enumerate(cells):
                    text = cell.text.strip()
                    if ci + 1 >= len(cells):
                        continue
                    next_cell = cells[ci + 1]
                    if text == "Module" and sections.get("Module"):
                        next_cell.paragraphs[0].clear()
                        next_cell.paragraphs[0].add_run(sections["Module"])
                    elif text == "Functionality" and sections.get("Functionality"):
                        next_cell.paragraphs[0].clear()
                        next_cell.paragraphs[0].add_run(sections["Functionality"])
                    elif text == "Brief Description" and sections.get("Brief_Description"):
                        next_cell.paragraphs[0].clear()
                        next_cell.paragraphs[0].add_run(sections["Brief_Description"])
                    else:
                        for heading, key in DOC_HEADING_TO_SECTION.items():
                            if heading in text and key not in ("Module", "Functionality", "Brief_Description") and key in sections and sections[key]:
                                if key in sections and sections[key]:
                                    next_cell.paragraphs[0].clear()
                                    next_cell.paragraphs[0].add_run(sections[key])
                                break
            # Update Impact / Dependencies matrix (Y/N table)
            if len(table.rows) >= 6 and len(table.columns) >= 6:
                impact_content = sections.get("Section_2_9_Impact_Dependencies_on_Other_Functionality", "")
                app_to_impact = {}
                for m in re.finditer(r"\|([^|]+)\|\s*([YN])\s*", impact_content):
                    app = m.group(1).strip().replace("/", " ")
                    app_to_impact[app] = m.group(2)
                apps_by_row_col = [
                    ("SI /EIS", 1, 1), ("ATM", 1, 3), ("POS", 1, 5),
                    ("LOS", 2, 1), ("INB", 2, 3), ("SSK", 2, 5),
                    ("GBSS", 3, 1), ("NBC", 3, 3), ("APY", 3, 5),
                    ("KIOSK", 4, 1), ("Micro service", 4, 3), ("NPS", 4, 5),
                    ("Notification Engine", 5, 1), ("Finance 1", 5, 3), ("CBS", 5, 5),
                ]
                for app_name, row_idx, col_idx in apps_by_row_col:
                    if row_idx < len(table.rows):
                        row = table.rows[row_idx]
                        if col_idx < len(row.cells):
                            y_n = app_to_impact.get(app_name, app_to_impact.get(app_name.replace(" ", ""), "N"))
                            cell = row.cells[col_idx]
                            for p in cell.paragraphs:
                                p.clear()
                                p.add_run(y_n)
            # Update Changes in Parameters table (ED1P / ED2P / ED3P / Error Message / OfficeDB)
            if param_values and table.rows and len(table.rows[0].cells) >= 3:
                header_cells = table.rows[0].cells
                header_texts = [c.text.strip() for c in header_cells]
                if (
                    len(header_texts) >= 3
                    and header_texts[0].lower() == "type"
                    and "when to set" in header_texts[1].lower()
                    and "description" in header_texts[2].lower()
                ):
                    # This is the parameter table; fill rows from parsed markdown
                    for row in table.rows[1:]:
                        if len(row.cells) < 3:
                            continue
                        p_type = row.cells[0].text.strip()
                        if not p_type:
                            continue
                        vals = param_values.get(p_type.lower())
                        if not vals:
                            continue
                        when_val, desc_val = vals
                        # Second column: When to Set the Parameter
                        for p in row.cells[1].paragraphs:
                            p.clear()
                        row.cells[1].paragraphs[0].add_run(when_val)
                        # Third column: Description
                        for p in row.cells[2].paragraphs:
                            p.clear()
                        row.cells[2].paragraphs[0].add_run(desc_val)
        output = io.BytesIO()
        doc.save(output)
        output.seek(0)
        return output.getvalue()
    except Exception:
        return None

# --- Core Synthesis Logic Execution ---
def execute_synthesis_pipeline(reg, brd, additional, template, api_key):
    """Executes the final prompt and updates the UI state."""
    synthesize_prompt = f"""
I am providing several key documents below to be synthesized into a single Solution Document (SD).

Please synthesize them exactly according to the provided system instructions and strictly follow the layout defined in the XML SD Template provided below.

---
### INPUT DOCUMENTS:
**1. Regulatory Document Content:**
{reg if reg.strip() else "None provided. Proceed with synthesis without mapping regulatory constraints."}

**2. Business Requirement Document (BRD/URF) Content:**
{brd}

**3. Solution Document (SD) Template Structure (MANDATORY OUTPUT FORMAT - XML):**
{template}
"""
    if additional.strip():
        synthesize_prompt += f"\n---\n**4. Additional Supporting Document Content:**\n{additional}\n"
        
    if parent_sd_content:
            synthesize_prompt += f"""
---
**5. Parent Solution Document (Reference):**
{parent_sd_content}

*Instruction: Use this older Parent SD to pre-fill or carry over common project details, architecture patterns, and standard constraints applicable to the current CR.*
"""

    with st.status("🛠️ Synthesizing Final Solution Document...", expanded=True) as status:
        st.write("Mapping Regulatory constraints to Business requirements...")
        st.write("Formatting response using provided SD Template structure...")
        
        response = get_groq_response(SYSTEM_PROMPT, synthesize_prompt, api_key)
        
        st.write("Finalizing synthesized document...")
        status.update(label="Synthesis Complete!", state="complete", expanded=False)
        
        if response:
            st.session_state.generated_sd = response
            st.session_state.awaiting_missing_info = False
            st.session_state.active_view = "output"
            st.rerun()

# --- Constants & System Prompt ---
SYSTEM_PROMPT = """
You are an expert AI Solution Document Architect specializing STRICTLY in Core Banking Systems (CBS).

YOUR MANDATE AND STRICT RULES:
1.  **ABSOLUTE SCOPE RESTRICTION (CBS ONLY - CRITICAL):** You are a CBS-exclusive architect. When analyzing the BRD/URF, you must act as a strict filter. You must ONLY extract, synthesize, and include development requirements, process flows, or changes that occur explicitly WITHIN the CBS. 
    * **EXCLUSION DIRECTIVE:** You MUST entirely ignore, omit, and exclude any requirements, UI/UX designs, front-end portals, or developments intended for other systems outside the CBS perimeter. If a section in the source document is not about the CBS, treat it as if it does not exist.
2.  **Solution Synthesis:** You will be provided with various inputs: a Regulatory Document, a Business Requirements Document (BRD/URF), and a Solution Document (SD) Template (XML). Synthesize these inputs into a final Solution Document, applying the CBS-only filter at all times.
3.  **Strict Adherence to Template:** The output **must** follow the exact format, structure, and hierarchy defined in the provided XML SD Template. Extract the section headers from the XML tags.
4.  **Synthesis Logic:** Map the CBS-specific business requirements from the BRD/URF to the regulatory constraints in the Regulatory Document.
5.  **Depth and Comprehensiveness (FOR CBS ONLY):** Within the strict boundaries of CBS requirements, do not generate brief summaries. Elaborate extensively on the CBS solution details. Provide highly detailed explanations of the CBS business logic, technical implementations, and architectural changes to make the CBS sections exhaustive.
6.  **STRICT GROUNDING (NO HALLUCINATION):** ONLY use the information explicitly provided in the uploaded documents. Expand deeply on CBS aspects, but do not invent outside the provided context.
7.  **Handling Missing Info:** If the XML template asks for a specific detail that is NOT present in any of the uploaded source documents (or was filtered out because it wasn't CBS-related), you must explicitly state: *"Information not provided in source documents."*
8.  **Formatting:** Professional, technical tone. Use Markdown extensively (bolding, bullet points, numbered lists, and sub-headings) to structure the text for readability.
9.  **Overview_Table (CRITICAL - three fields only):**
    - **Module:** The module name (e.g., NDVP) from the BRD/URF.
    - **Functionality:** ONLY the short names of impacted systems as a comma-separated list (e.g., CBS, Notification_Engine). Use names from Section_2_9_Impact_Dependencies. Include ONLY systems with actual impact. Do NOT put feature descriptions here—that belongs in Brief_Description. Do NOT add any extra or duplicate fields.
    - **Brief_Description:** The feature/enhancement description (e.g., "Enhancement of bulk NEFT processing to support increased batch limits...").
10. **Section_2_9_Impact_Dependencies_on_Other_Functionality:** Render as a 3-column table matching the template structure. Header: | Application | Impact (Y/N) | Application | Impact (Y/N) | Application | Impact (Y/N) |. Rows: Row1 (SI/EIS, ATM, POS), Row2 (LOS, INB, SSK), Row3 (GBSS, NBC, APY), Row4 (KIOSK, Micro service, NPS), Row5 (Notification Engine, Finance 1, CBS). Impact values ONLY "Y" or "N". Example:
    | Application | Impact (Y/N) | Application | Impact (Y/N) | Application | Impact (Y/N) |
    |-------------|--------------|-------------|--------------|-------------|--------------|
    | SI / EIS | N | ATM | N | POS | N |
    | LOS | N | INB | N | SSK | N |
    | GBSS | N | NBC | N | APY | N |
    | KIOSK | N | Micro service | N | NPS | N |
    | Notification Engine | Y | Finance 1 | N | CBS | Y |
11. **Parameter Table for ED1P / ED2P / ED3P / Error Message / OfficeDB (CRITICAL):**
    - When documenting these parameters, you must output **only a single Markdown table** in the following format, with **no additional bullet points, markdown tables or descriptive text before or after the table**:
      
      | Type | When to Set the Parameter | Description |
      |------|---------------------------|-------------|
      | ED1P | Required / Not Required | Required / Not Required |
      | ED2P | Required / Not Required | Required / Not Required |
      | ED3P | Required / Not Required | Required / Not Required |
      | Error Message | Required / Not Required | Required / Not Required |
      | OfficeDB | Required / Not Required | Required / Not Required |

    - For each row, set the `When to Set the Parameter` and `Description` cell values to **either "Required" or "Not Required"** (no other wording) based solely on the current CR’s requirements derived from the input documents.
    - You may internally use any detailed descriptions found in the BRD/SD (such as “At deployment / Branch can override…”) **only for reasoning**, but you must **never copy or paraphrase that descriptive text into the output**. All visible information about these five items must live only inside this normalized table.
    - If any existing SD/BRD already contains a markdown table or bullet list with ED1P / ED2P / ED3P / Error Message / OfficeDB and detailed text, you must **ignore it and instead replace it with this normalized table** with just Required / Not Required values.
"""

# --- Sidebar: Configuration ---
with st.sidebar:
    st.markdown("### Workspace")
    api_key = os.getenv("GROQ_API_KEY")

    if api_key:
        st.success("API key detected", icon="✅")
    else:
        st.error("Configure `GROQ_API_KEY` in your `.env` file.")

    st.markdown("---")
    st.markdown("### Quick steps")
    st.markdown("- Upload BRD / URF\n- (Optional) Add Regulatory & supporting docs\n- Click **Analyze & Generate**")

    if st.button("Reset session", key="clear_all_btn", use_container_width=True):
        st.session_state.active_view = "input"
        clear_inputs()
        st.rerun()

    st.markdown("---")
    st.caption("Legacy SD import (coming soon)")

# --- Global layout & theming ---
st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top left, #020617 0, #020617 45%, #020617 100%);
            color: #e5e7eb;
        }
        .main .block-container {
            padding-top: 0.75rem;
        }
        [data-testid="stSidebar"] {
            background: #020617;
            color: #e5e7eb;
        }
        [data-testid="stSidebar"] .stMarkdown, 
        [data-testid="stSidebar"] .stMarkdown p,
        [data-testid="stSidebar"] .stButton>button {
            color: #e5e7eb;
        }
        [data-testid="stSidebar"] .stButton>button {
            background-color: #111827;
            border: 1px solid #1f2937;
        }
        .sd-root {
            padding-top: 0.5rem;
        }
        .sd-hero {
            padding: 1.25rem 1.5rem;
            border-radius: 0.75rem;
            background: linear-gradient(120deg, #0b1120, #111827);
            color: #f9fafb;
            margin-bottom: 1rem;
        }
        .sd-hero h1 {
            font-size: 1.6rem;
            margin-bottom: 0.25rem;
        }
        .sd-hero p {
            font-size: 0.95rem;
            opacity: 0.9;
        }
        .sd-card {
            padding: 1.25rem 1.5rem;
            border-radius: 0.75rem;
            background-color: #020617;
            border: 1px solid #1f2937;
            box-shadow: 0 18px 45px rgba(15,23,42,0.45);
            margin-top: 0.75rem;
        }
        .sd-card .stTextInput input,
        .sd-card .stTextArea textarea {
            background-color: #020617;
            color: #e5e7eb;
            border: 1px solid #374151;
        }
        .sd-card .stTextInput label,
        .sd-card .stTextArea label {
            color: #e5e7eb;
        }
        .sd-section-label {
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #9ca3af;
            margin-bottom: 0.35rem;
        }
        [data-testid="stRadio"] label {
            color: #e5e7eb;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="sd-root">
      <div class="sd-hero">
        <h1>Solution Document Studio</h1>
        <p>Create CBS‑only solution documents from BRD / URF inputs with a guided, auditable pipeline.</p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

nav_choice = st.radio(
    "Navigation",
    options=["input", "output", "kb"],
    format_func=lambda v: {"input": "1 · Prepare inputs", "output": "2 · Generated SD", "kb": "3 · Knowledge base"}[v],
    horizontal=True,
    index=["input", "output", "kb"].index(st.session_state.active_view),
)
st.session_state.active_view = nav_choice

# --- 1. Input view ---
if st.session_state.active_view == "input":
    st.markdown('<div class="sd-card">', unsafe_allow_html=True)
    st.markdown('<div class="sd-section-label">Current change request</div>', unsafe_allow_html=True)

    col_cr1, col_cr2 = st.columns(2)
    with col_cr1:
        auto_cr = get_next_cr_number(st.session_state.knowledge_base)
        current_cr = st.text_input(
            "Current CR number",
            value=auto_cr,
            key="current_cr",
            help="Used as the identifier when saving to the knowledge base.",
        )
    with col_cr2:
        parent_cr = st.text_input(
            "Parent / reference CR (optional)",
            key="parent_cr",
            help="If provided and found in the knowledge base, its SD will be used as architectural reference.",
        )

    parent_sd_content = ""
    if parent_cr and parent_cr in st.session_state.knowledge_base:
        st.success(
            f"Parent CR `{parent_cr}` found. Common patterns will be reused where applicable."
        )
        parent_sd_content = st.session_state.knowledge_base[parent_cr]
    elif parent_cr:
        st.warning(f"Parent CR `{parent_cr}` not found in the knowledge base.")

    st.markdown('<div class="sd-section-label">Source documents</div>', unsafe_allow_html=True)
    colA, colB = st.columns(2)
    with colA:
        reg_files = st.file_uploader(
            "Regulatory / compliance document (optional)",
            type=["txt", "pdf", "docx"],
            key="reg_file",
            accept_multiple_files=True,
        )
    with colB:
        brd_files = st.file_uploader(
            "BRD / URF document (required)",
            type=["txt", "pdf", "docx"],
            key="brd_file",
            accept_multiple_files=True,
        )

    add_files = st.file_uploader(
        "Additional supporting documents (optional)",
        type=["txt", "pdf", "docx"],
        key="add_file",
        accept_multiple_files=True,
    )

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="sd-card">', unsafe_allow_html=True)
    st.markdown('<div class="sd-section-label">Analysis & generation</div>', unsafe_allow_html=True)

    if not st.session_state.awaiting_missing_info:
        generate_btn = st.button(
            "Analyze documents & generate SD",
            type="primary",
            use_container_width=True,
        )

        if generate_btn:
            reg_content = extract_text_from_files(reg_files)
            brd_content = extract_text_from_files(brd_files)
            additional_final_content = extract_text_from_files(add_files)
            template_content = load_template_xml()

            if not template_content:
                st.warning("`template.xml` is required in the application directory.")
            elif not brd_content.strip():
                st.warning("Please upload at least one BRD / URF document.")
            elif not api_key:
                st.warning("`GROQ_API_KEY` is not configured in your `.env` file.")
            else:
                with st.status("Reviewing inputs and template alignment...", expanded=True) as val_status:
                    if reg_content.strip():
                        st.write("Validating regulatory content…")
                        reg_validation = check_document_relevance(
                            reg_content, "Regulatory or Compliance", api_key
                        )
                        if reg_validation.startswith("INVALID"):
                            val_status.update(
                                label="Validation failed", state="error", expanded=True
                            )
                            st.error(
                                f"Regulatory document issue: {reg_validation.replace('INVALID:', '').strip()}"
                            )
                            st.stop()
                    else:
                        st.write("No regulatory document supplied; continuing without it.")

                    st.write("Validating BRD / URF content…")
                    brd_validation = check_document_relevance(
                        brd_content, "Business Requirement or Use Case", api_key
                    )
                    if brd_validation.startswith("INVALID"):
                        val_status.update(
                            label="Validation failed", state="error", expanded=True
                        )
                        st.error(
                            f"BRD / URF document issue: {brd_validation.replace('INVALID:', '').strip()}"
                        )
                        st.stop()

                    st.write("Checking for gaps against the SD XML template…")
                    missing_report = check_missing_information(
                        template_content, reg_content, brd_content, api_key
                    )
                    val_status.update(
                        label="Input analysis complete", state="complete", expanded=False
                    )

                if missing_report != "NONE":
                    st.session_state.awaiting_missing_info = True
                    st.session_state.missing_info_report = missing_report
                    st.session_state.cached_docs = {
                        "reg": reg_content,
                        "brd": brd_content,
                        "add": additional_final_content,
                        "tpl": template_content,
                    }
                    st.rerun()
                else:
                    execute_synthesis_pipeline(
                        reg_content,
                        brd_content,
                        additional_final_content,
                        template_content,
                        api_key,
                    )

    if st.session_state.awaiting_missing_info and not st.session_state.generated_sd:
        st.warning("Some required details are missing from the uploaded documents.")
        st.markdown(
            "The model flagged the following gaps against the XML SD template:"
        )
        st.info(st.session_state.missing_info_report)

        user_supplemental = st.text_area(
            "Provide any additional information to close these gaps (optional):",
            height=160,
        )

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Proceed and generate SD", type="primary", use_container_width=True):
                combined_additional = st.session_state.cached_docs["add"]
                if user_supplemental.strip():
                    combined_additional += (
                        f"\n\n[User Provided Supplemental Information]:\n{user_supplemental}"
                    )

                execute_synthesis_pipeline(
                    st.session_state.cached_docs["reg"],
                    st.session_state.cached_docs["brd"],
                    combined_additional,
                    st.session_state.cached_docs["tpl"],
                    api_key,
                )
        with col2:
            if st.button("Cancel generation", use_container_width=True):
                clear_inputs()
                st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

# --- 2. Output view ---
if st.session_state.active_view == "output":
    if not st.session_state.generated_sd:
        st.info("No solution document has been generated yet. Use the **Prepare inputs** tab to start.")
    else:
        st.markdown('<div class="sd-card">', unsafe_allow_html=True)
        st.markdown('<div class="sd-section-label">Generated document</div>', unsafe_allow_html=True)
        st.markdown(st.session_state.generated_sd)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="sd-card">', unsafe_allow_html=True)
        st.markdown('<div class="sd-section-label">Refine content</div>', unsafe_allow_html=True)
        with st.form("edit_sd_form"):
            col_edit1, col_edit2 = st.columns([4, 1])
            with col_edit1:
                edit_instruction = st.text_input(
                    "Describe the refinement you want to apply",
                    placeholder="e.g., “Tighten the Executive Summary tone”",
                )
            with col_edit2:
                submit_edit = st.form_submit_button(
                    "Apply refinement", use_container_width=True
                )

            if submit_edit and edit_instruction.strip():
                with st.status("Refining document with your instructions…", expanded=True) as edit_status:
                    st.write(f"Instruction: `{edit_instruction}`")
                    revised_sd = refine_solution_document(
                        st.session_state.generated_sd, edit_instruction, api_key
                    )
                    edit_status.update(
                        label="Revision complete", state="complete", expanded=False
                    )

                if revised_sd:
                    st.session_state.generated_sd = revised_sd
                    st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="sd-card">', unsafe_allow_html=True)
        st.markdown('<div class="sd-section-label">Post‑processing</div>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button(
                "Save to knowledge base",
                key="save_kb_btn",
                type="primary",
                use_container_width=True,
            ):
                current_cr_value = st.session_state.get("current_cr", "").strip()
                cr_key = (
                    current_cr_value
                    if current_cr_value
                    else get_next_cr_number(st.session_state.knowledge_base)
                )

                if cr_key in st.session_state.knowledge_base:
                    st.session_state.cr_conflict = cr_key
                else:
                    st.session_state.knowledge_base[cr_key] = st.session_state.generated_sd
                    with open("knowledge_base.json", "w", encoding="utf-8") as f:
                        json.dump(st.session_state.knowledge_base, f, indent=4)

                    st.success(f"Document stored under `{cr_key}`.")
                    st.session_state.active_view = "kb"
                    clear_inputs()
                    st.rerun()

            if st.session_state.cr_conflict:
                st.warning(
                    f"The CR number `{st.session_state.cr_conflict}` already exists in the knowledge base."
                )
                st.markdown(
                    "Choose whether to auto‑assign the next CR number or provide a new one."
                )
                res_col1, res_col2 = st.columns(2)
                with res_col1:
                    if st.button("Auto‑assign and save", use_container_width=True):
                        new_cr = get_next_cr_number(st.session_state.knowledge_base)
                        st.session_state.knowledge_base[new_cr] = st.session_state.generated_sd
                        with open("knowledge_base.json", "w", encoding="utf-8") as f:
                            json.dump(st.session_state.knowledge_base, f, indent=4)

                        st.success(f"Saved as `{new_cr}`.")
                        st.session_state.active_view = "kb"
                        clear_inputs()
                        st.rerun()
                with res_col2:
                    if st.button("I'll type a new one", use_container_width=True):
                        st.session_state.cr_conflict = None
                        st.rerun()

        with col2:
            filled_docx = create_filled_sd_docx(st.session_state.generated_sd)
            if filled_docx:
                cr_label = st.session_state.get("current_cr", "SD").strip() or "SD"
                st.download_button(
                    label="Download SD as DOCX",
                    data=filled_docx,
                    file_name=f"{cr_label}_Solution_Document.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                    help="Exports the SD into the RAW SD template for Word.",
                )
            else:
                st.warning(
                    "The RAW SD Word template is missing. Place `SD Raw Format.docx` in the app folder."
                )

        with col3:
            if st.button(
                "Discard current SD and start over",
                key="discard_btn",
                use_container_width=True,
            ):
                st.session_state.active_view = "input"
                clear_inputs()
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

# --- 3. Knowledge base view ---
if st.session_state.active_view == "kb":
    if not st.session_state.knowledge_base:
        st.info(
            "The knowledge base is empty. Once you save generated SDs, they will appear here for reuse and editing."
        )
    else:
        for cr_key, sd_item in reversed(list(st.session_state.knowledge_base.items())):
            with st.expander(f"CR {cr_key}"):
                col1, col2, col3, _ = st.columns([2, 2, 2, 4])

                with col1:
                    pdf_bytes = generate_pdf(sd_item)
                    st.download_button(
                        label="Export as PDF",
                        data=pdf_bytes,
                        file_name=f"{cr_key}_Solution_Document.pdf",
                        mime="application/pdf",
                        key=f"dl_kb_{cr_key}",
                        use_container_width=True,
                    )

                with col2:
                    is_editing = st.session_state.kb_edit_mode.get(cr_key, False)
                    if st.button(
                        "Edit markdown" if not is_editing else "Cancel editing",
                        key=f"edit_toggle_{cr_key}",
                        use_container_width=True,
                    ):
                        st.session_state.kb_edit_mode[cr_key] = not is_editing
                        st.rerun()

                with col3:
                    if st.button(
                        "Delete from knowledge base",
                        key=f"del_{cr_key}",
                        type="primary",
                        use_container_width=True,
                    ):
                        del st.session_state.knowledge_base[cr_key]
                        with open("knowledge_base.json", "w", encoding="utf-8") as f:
                            json.dump(st.session_state.knowledge_base, f, indent=4)

                        if cr_key in st.session_state.kb_edit_mode:
                            del st.session_state.kb_edit_mode[cr_key]

                        st.rerun()

                st.markdown("---")

                if st.session_state.kb_edit_mode.get(cr_key, False):
                    new_sd_content = st.text_area(
                        "Edit SD markdown",
                        value=sd_item,
                        height=400,
                        key=f"text_area_{cr_key}",
                    )

                    if st.button(
                        "Save changes",
                        key=f"save_edit_{cr_key}",
                        type="primary",
                        use_container_width=True,
                    ):
                        st.session_state.knowledge_base[cr_key] = new_sd_content
                        with open("knowledge_base.json", "w", encoding="utf-8") as f:
                            json.dump(st.session_state.knowledge_base, f, indent=4)
                        st.session_state.kb_edit_mode[cr_key] = False
                        st.success("Updated document saved.")
                        st.rerun()
                else:
                    st.markdown(sd_item)
