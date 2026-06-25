import os
import sys
import glob
import io
import zipfile
import xml.etree.ElementTree as ET
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
import streamlit as st

# LangChain and Agent Imports
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# Force UTF-8 output encoding for Windows consoles
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# Load environment variables
load_dotenv()

# Set up page configurations
st.set_page_config(
    page_title="ThingWorx Code Auditor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 1. CORE XML PARSING UTILITIES (UNIFIED)
# ==========================================

def parse_entity_info(xml_content: Any, source_identifier: str) -> Optional[Dict[str, Any]]:
    """Parse raw XML content (bytes or str) and return details of the ThingWorx entity."""
    try:
        if isinstance(xml_content, str):
            xml_bytes = xml_content.encode("utf-8", errors="ignore")
        else:
            xml_bytes = xml_content
            
        root = ET.fromstring(xml_bytes)
        
        entity_name = "Unknown"
        entity_type = "Unknown"
        
        things = root.findall(".//Thing")
        thing_shapes = root.findall(".//ThingShape")
        thing_templates = root.findall(".//ThingTemplate")
        
        if things:
            entity_name = things[0].attrib.get("name", "Unnamed Thing")
            entity_type = "Thing"
        elif thing_shapes:
            entity_name = thing_shapes[0].attrib.get("name", "Unnamed ThingShape")
            entity_type = "ThingShape"
        elif thing_templates:
            entity_name = thing_templates[0].attrib.get("name", "Unnamed ThingTemplate")
            entity_type = "ThingTemplate"
        else:
            # Fallback scan for generic ThingWorx child nodes with a name attribute
            for child in root:
                if child.attrib.get("name"):
                    entity_name = child.attrib.get("name")
                    entity_type = child.tag
                    break
                    
        service_impls = root.findall(".//ServiceImplementation")
        if not service_impls:
            return None
            
        services = []
        for impl in service_impls:
            name = impl.attrib.get("name")
            handler = impl.attrib.get("handlerName", "Script")
            desc = impl.attrib.get("description", "")
            services.append({
                "name": name,
                "handler": handler,
                "description": desc
            })
            
        return {
            "entity_name": entity_name,
            "entity_type": entity_type,
            "services": services,
            "file_path": source_identifier
        }
    except Exception as e:
        print(f"Error parsing XML from {source_identifier}: {e}", file=sys.stderr)
        return None


def _extract_service_code_from_content(xml_content: Any, service_name: str, source_identifier: str) -> Dict[str, Any]:
    """Parse raw XML content (bytes or str) to extract service code, parameters, and result types."""
    try:
        if isinstance(xml_content, str):
            xml_bytes = xml_content.encode("utf-8", errors="ignore")
        else:
            xml_bytes = xml_content
            
        root = ET.fromstring(xml_bytes)
        
        # 1. Find service implementation
        service_impl = None
        for impl in root.findall(".//ServiceImplementation"):
            if impl.attrib.get("name") == service_name:
                service_impl = impl
                break
                
        if service_impl is None:
            return {"error": f"Service implementation for '{service_name}' not found in '{source_identifier}'."}
            
        code_node = service_impl.find(".//code")
        code_text = code_node.text if code_node is not None else ""
        handler_name = service_impl.attrib.get("handlerName", "Script")
        
        # 2. Find matching service definition
        service_def = None
        for definition in root.findall(".//ServiceDefinition"):
            if definition.attrib.get("name") == service_name:
                service_def = definition
                break
                
        parameters = []
        result_type = "Unknown"
        
        if service_def is not None:
            result_node = service_def.find("ResultType")
            if result_node is not None:
                result_type = result_node.attrib.get("baseType", "Unknown")
                
            param_defs = service_def.findall(".//ParameterDefinitions/FieldDefinition")
            for field in param_defs:
                parameters.append({
                    "name": field.attrib.get("name"),
                    "baseType": field.attrib.get("baseType"),
                    "description": field.attrib.get("description", "")
                })
                
        entity_name = "Unknown"
        things = root.findall(".//Thing")
        thing_shapes = root.findall(".//ThingShape")
        thing_templates = root.findall(".//ThingTemplate")
        if things:
            entity_name = things[0].attrib.get("name", "Unknown Thing")
        elif thing_shapes:
            entity_name = thing_shapes[0].attrib.get("name", "Unknown ThingShape")
        elif thing_templates:
            entity_name = thing_templates[0].attrib.get("name", "Unknown ThingTemplate")
            
        return {
            "entity_name": entity_name,
            "service_name": service_name,
            "handler": handler_name,
            "parameters": parameters,
            "result_type": result_type,
            "code": code_text.strip() if code_text else ""
        }
    except Exception as e:
        return {"error": f"Error parsing service {service_name} from {source_identifier}: {e}"}


def _extract_thingworx_service_code(xml_file_path: str, service_name: str) -> Dict[str, Any]:
    """Resolves whether to parse XML from local disk or in-memory zip file contents."""
    # Scenario A: Check in-memory zip files first
    if "zip_xml_contents" in st.session_state and xml_file_path in st.session_state.zip_xml_contents:
        xml_content = st.session_state.zip_xml_contents[xml_file_path]
        return _extract_service_code_from_content(xml_content, service_name, xml_file_path)
        
    # Scenario B: Check local file system
    if os.path.exists(xml_file_path):
        try:
            with open(xml_file_path, "r", encoding="utf-8") as f:
                content = f.read()
            return _extract_service_code_from_content(content, service_name, xml_file_path)
        except Exception as e:
            return {"error": f"Failed to read local file {xml_file_path}: {e}"}
            
    return {"error": f"Source file reference '{xml_file_path}' could not be resolved locally or in memory."}


@tool
def extract_thingworx_service_code(xml_file_path: str, service_name: str) -> Dict[str, Any]:
    """Parse a specific XML file to extract the implementation code, parameters, and result type of a service."""
    return _extract_thingworx_service_code(xml_file_path, service_name)


def run_review(details: Dict[str, Any], selected_entity: Dict[str, Any], deepseek_key: str, review_key: str, audit_triggered_key: str):
    if not deepseek_key:
        st.session_state[audit_triggered_key] = False
        st.error("DEEPSEEK_API_KEY is missing. Please add it to your local .env or Streamlit Secrets configuration.")
        return
        
    with st.spinner("AI Agent analyzing service implementation..."):
        try:
            # Capture snapshot of zip contents in the main thread (thread-safe for background worker)
            zip_xml_contents_snapshot = dict(st.session_state.zip_xml_contents)
            
            # Define local tool using closure to bypass Streamlit's multi-threading context limitations
            @tool("extract_thingworx_service_code")
            def extract_thingworx_service_code_local(xml_file_path: str, service_name: str) -> Dict[str, Any]:
                """Parse a specific XML file to extract the implementation code, parameters, and result type of a service."""
                if xml_file_path in zip_xml_contents_snapshot:
                    xml_content = zip_xml_contents_snapshot[xml_file_path]
                    return _extract_service_code_from_content(xml_content, service_name, xml_file_path)
                    
                if os.path.exists(xml_file_path):
                    try:
                        with open(xml_file_path, "rb") as f:
                            content = f.read()
                        return _extract_service_code_from_content(content, service_name, xml_file_path)
                    except Exception as e:
                        return {"error": f"Failed to read local file {xml_file_path}: {e}"}
                        
                return {"error": f"Source file reference '{xml_file_path}' could not be resolved locally or in memory."}

            # Initialize model
            model_name = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
            deepseek_model = ChatOpenAI(
                model=model_name,
                api_key=deepseek_key,
                base_url="https://api.deepseek.com",
                temperature=0,
            )

            # Create ReAct agent
            agent = create_agent(
                model=deepseek_model,
                tools=[extract_thingworx_service_code_local],
                system_prompt=(
                    "You are an expert Principal ThingWorx Architect and JavaScript/SQL Code Auditor.\n\n"
                    "Your objective is to review the code of a specific service from an XML export. "
                    "You are provided with a tool 'extract_thingworx_service_code' to fetch the code signature and contents.\n\n"
                    "When performing the review, you must structure your report into the following sections:\n"
                    "1. **Service Summary**: Details like name, handler, parameters, and return type.\n"
                    "2. **Exception Handling**: Check if the code is safely wrapped in try-catch blocks. Check for proper error logging (i.e., `logger.error('message', e)` rather than string concatenation which discards stack traces).\n"
                    "3. **Performance & Efficiency**: Scan for nested loops (O(N*2)), redundant database/file listing queries, inefficient InfoTable processing (sorting/filtering in JS loops instead of using standard table filters), and timeouts.\n"
                    "4. **Best Practices**: Variable declarations, global scope leaks, unused variables/inputs, naming conventions, and hardcoded values.\n"
                    "5. **Security**: Hardcoded URLs, credentials, tokens, or injection vulnerabilities.\n"
                    "6. **Prioritized Recommendations Table**: A markdown table summarizing the findings with columns: Priority (CRITICAL, HIGH, MEDIUM, LOW), Recommendation, and Description.\n"
                    "7. **Suggested Refactored Code**: Provide a complete, fully refactored, and corrected version of the service code incorporating all the key recommendations (including proper exception handling, scope declarations, and performance fixes) inside a clean, syntax-highlighted code block.\n\n"
                    "IMPORTANT constraints:\n"
                    "- Do not use any emojis (e.g. no 🔍, ⚠️, ❌, etc.) or non-ASCII characters in your responses.\n"
                    "- Output ONLY clean, professional markdown in technical English."
                ),
            )

            query = (
                f"Please extract the service code and run a full code review audit on service "
                f"'{details['service_name']}' located inside the entity XML file: '{selected_entity['file_path']}'."
            )

            # Invoke agent
            result = agent.invoke(
                {"messages": [{"role": "user", "content": query}]},
                config={"recursion_limit": 50},
            )

            report = result["messages"][-1].content
            
            # Format severity terms with visual markers for the Streamlit UI
            formatted_report = report.replace("CRITICAL", "🟥 **CRITICAL**") \
                                     .replace("HIGH", "🟧 **HIGH**") \
                                     .replace("MEDIUM", "🟨 **MEDIUM**") \
                                     .replace("LOW", "🟩 **LOW**")
                                     
            st.session_state[review_key] = formatted_report
            st.session_state[audit_triggered_key] = False
            st.success("Audit complete!")
            st.rerun()
        except Exception as e:
            st.session_state[audit_triggered_key] = False
            st.error(f"An error occurred during agent execution: {e}")


# ==========================================
# 2. STYLING SYSTEM
# ==========================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    html, body, [data-testid="stSidebar"] {
        font-family: 'Outfit', sans-serif;
    }

    /* Glassmorphism Info Card */
    .service-info-card {
        background: rgba(17, 25, 40, 0.65);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 24px;
    }

    .service-info-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 4px;
    }

    .service-info-meta {
        font-size: 0.95rem;
        color: #94a3b8;
        margin-bottom: 12px;
    }

    .neon-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 6px;
        font-family: monospace;
        font-size: 0.85rem;
        background: rgba(0, 210, 255, 0.08);
        border: 1px solid #00d2ff;
        color: #00d2ff;
        margin-right: 12px;
        box-shadow: 0 0 10px rgba(0, 210, 255, 0.15);
    }

    .badge-returns {
        border-color: #a5b4fc;
        color: #a5b4fc;
        background: rgba(165, 180, 252, 0.08);
        box-shadow: 0 0 10px rgba(165, 180, 252, 0.15);
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. SIDEBAR NAVIGATION & SCANNING
# ==========================================

st.sidebar.title("ThingWorx Auditor")
st.sidebar.write("Upload a ZIP archive or drop folder files (XML entities under Things, ThingTemplates, or ThingShapes) to review code quality using LLM Agent.")

if "entities" not in st.session_state:
    st.session_state.entities = []
if "zip_xml_contents" not in st.session_state:
    st.session_state.zip_xml_contents = {}

# Single uploader supporting both ZIP files and XML files
uploaded_files = st.sidebar.file_uploader(
    "Upload ZIP Archive or XML Files",
    type=["zip", "xml"],
    accept_multiple_files=True,
    help="You can upload a Solution ZIP file, or select/drag multiple XML files directly from your Entities folder."
)

if uploaded_files:
    if st.sidebar.button("Process Uploaded Files", type="primary", use_container_width=True):
        with st.sidebar.spinner("Processing files..."):
            try:
                zip_contents = {}
                scanned_entities = []
                
                # Helper to check if any parent directory contains Things, ThingTemplates, or ThingShapes
                def is_valid_thingworx_path(path: str) -> bool:
                    normalized = path.replace("\\", "/").lower()
                    parts = normalized.split("/")
                    valid_folders = {"things", "thingtemplates", "thingshapes"}
                    if len(parts) > 1:
                        return any(p in valid_folders for p in parts[:-1])
                    return False
                
                def extract_xml_from_zip(zip_data, prefix_path=""):
                    try:
                        with zipfile.ZipFile(zip_data) as z:
                            for name in z.namelist():
                                if name.endswith("/"):
                                    continue
                                
                                virtual_path = f"{prefix_path}/{name}" if prefix_path else name
                                
                                if name.lower().endswith(".zip"):
                                    with z.open(name) as nested_f:
                                        nested_zip_bytes = nested_f.read()
                                    nested_zip_stream = io.BytesIO(nested_zip_bytes)
                                    extract_xml_from_zip(nested_zip_stream, prefix_path=virtual_path)
                                elif name.lower().endswith(".xml"):
                                    # Ensure the XML path inside zip belongs to Things, ThingTemplates, or ThingShapes
                                    if is_valid_thingworx_path(virtual_path):
                                        with z.open(name) as f:
                                            xml_bytes = f.read()
                                        info = parse_entity_info(xml_bytes, virtual_path)
                                        if info and info.get("entity_type", "").lower() in {"thing", "thingtemplate", "thingshape"}:
                                            zip_contents[virtual_path] = xml_bytes
                                            scanned_entities.append(info)
                    except Exception as e:
                        print(f"Error scanning ZIP at '{prefix_path}': {e}", file=sys.stderr)
                
                for uploaded_file in uploaded_files:
                    file_name = uploaded_file.name
                    file_bytes = uploaded_file.read()
                    
                    if file_name.lower().endswith(".zip"):
                        zip_stream = io.BytesIO(file_bytes)
                        extract_xml_from_zip(zip_stream)
                    elif file_name.lower().endswith(".xml"):
                        info = parse_entity_info(file_bytes, file_name)
                        # For direct XML upload, if we don't have path metadata, check if the parsed entity type is correct
                        if info and info.get("entity_type", "").lower() in {"thing", "thingtemplate", "thingshape"}:
                            zip_contents[file_name] = file_bytes
                            scanned_entities.append(info)
                
                st.session_state.zip_xml_contents = zip_contents
                st.session_state.entities = scanned_entities
                
                if scanned_entities:
                    st.sidebar.success(f"Successfully processed {len(scanned_entities)} entity files!")
                else:
                    st.sidebar.warning("No valid XML entities (Things, ThingTemplates, or ThingShapes containing services) found.")
            except Exception as e:
                st.sidebar.error(f"Failed to process files: {e}")

# Selectors from scanning results
selected_entity = None
selected_service = None

if st.session_state.entities:
    entity_names = [e["entity_name"] for e in st.session_state.entities]
    selected_entity_name = st.sidebar.selectbox("Select Entity", entity_names)
    
    # Get services of active entity
    active_entity = next(e for e in st.session_state.entities if e["entity_name"] == selected_entity_name)
    
    service_names = [s["name"] for s in active_entity["services"]]
    selected_service_name = st.sidebar.selectbox("Select Service", service_names)
    
    selected_entity = active_entity
    selected_service = next(s for s in active_entity["services"] if s["name"] == selected_service_name)


# ==========================================
# 4. MAIN WORKSPACE VIEW
# ==========================================

st.title("ThingWorx XML Code Auditor")

if not selected_entity or not selected_service:
    st.info("👈 Please scan the directory or upload a ZIP file, then select an entity and service to begin.")
else:
    # Resolve the details
    details = _extract_thingworx_service_code(selected_entity["file_path"], selected_service["name"])
    
    if "error" in details:
        st.error(f"Error loading service: {details['error']}")
    else:
        # Render metadata header
        params_text = ", ".join([f"{p['name']}: {p['baseType']}" for p in details["parameters"]]) if details["parameters"] else "None"
        
        st.markdown(f"""
        <div class="service-info-card">
            <div class="service-info-title">{details['service_name']}</div>
            <div class="service-info-meta">Entity: {details['entity_name']} | Handler: {details['handler']}</div>
            <div>
                <span class="neon-badge">Inputs: {len(details['parameters'])} param(s) ({params_text})</span>
                <span class="neon-badge badge-returns">Returns: {details['result_type']}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Resolve API Key: check Streamlit cloud secrets first, then environment
        deepseek_key = None
        try:
            deepseek_key = st.secrets.get("DEEPSEEK_API_KEY")
        except Exception:
            pass
        
        if not deepseek_key:
            deepseek_key = os.getenv("DEEPSEEK_API_KEY")

        # Place reviews inside session state to persist between interactions
        review_key = f"review_{details['entity_name']}_{details['service_name']}"
        if review_key not in st.session_state:
            st.session_state[review_key] = None

        audit_triggered_key = f"audit_triggered_{details['entity_name']}_{details['service_name']}"
        if audit_triggered_key not in st.session_state:
            st.session_state[audit_triggered_key] = False

        has_review = st.session_state[review_key] is not None
        should_collapse = has_review or st.session_state[audit_triggered_key]

        # DYNAMIC LAYOUT BASED ON REVIEW STATE
        if not should_collapse:
            # 1. Full-width Source Code display
            st.subheader("Source Code")
            st.code(details["code"], language="javascript", line_numbers=True)
            
            st.markdown("---")
            
            # 2. Review Trigger Button below
            st.subheader("AI Code Review Audit")
            review_btn = st.button("Run AI Code Review", type="primary", use_container_width=True)
            
            if review_btn:
                st.session_state[audit_triggered_key] = True
                st.rerun()
            else:
                st.info("No audit has been performed for this service yet. Click the button above to run the review.")
        else:
            # 1. Collapsed Source Code expander
            st.subheader("Source Code")
            with st.expander("View Source Code", expanded=False):
                st.code(details["code"], language="javascript", line_numbers=True)
                
            st.markdown("---")
            
            # 2. Review results and trigger button
            st.subheader("AI Code Review Audit")
            
            if st.session_state[audit_triggered_key] and not has_review:
                # Trigger the review run (will show the spinner)
                run_review(details, selected_entity, deepseek_key, review_key, audit_triggered_key)
            else:
                # Allow re-running the audit
                review_btn = st.button("Re-run AI Code Review", type="secondary", use_container_width=True)
                
                if review_btn:
                    st.session_state[review_key] = None
                    st.session_state[audit_triggered_key] = True
                    st.rerun()
                    
                if has_review:
                    st.markdown("### Audit Report Findings")
                    st.markdown(st.session_state[review_key])
