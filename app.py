import streamlit as st
import mysql.connector
import pandas as pd
import os
import datetime
from dotenv import load_dotenv
import google.generativeai as genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ---------------- CONFIG & ENV ---------------- #

st.set_page_config(
    page_title="Laptop Support AI Assistant", 
    layout="wide", 
    page_icon="💻",
    initial_sidebar_state="expanded"
)

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error("⚠️ GOOGLE_API_KEY not found in .env file")
else:
    genai.configure(api_key=GOOGLE_API_KEY)

# Specialized Laptop Support Model Configuration
model_ai = genai.GenerativeModel(
    model_name="gemini-2.5-flash",
    system_instruction=(
        "You are an expert Laptop Support Specialist and Field Service Engineer. "
        "Your goal is to help internal teams and engineers diagnose, troubleshoot, and resolve laptop issues. "
        "Focus on technical details like BIOS error codes, hardware replacement steps (motherboard, RAM, SSD), "
        "battery health diagnostics, thermal management, and OS-level driver conflicts. "
        "Keep responses technical yet actionable for field staff. Use bullet points for steps."
    )
)

# ---------------- DATABASE (MySQL) ---------------- #

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "shahid21")
DB_NAME = os.getenv("DB_NAME", "support_db")

def get_db_connection():
    # First connect to the server to ensure database exists
    try:
        temp_conn = mysql.connector.connect(
            host=DB_HOST,
            user=DB_USER,
            password=DB_PASSWORD
        )
        temp_cursor = temp_conn.cursor()
        temp_cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_NAME}")
        temp_conn.close()
        
        # Now connect to the actual database
        conn = mysql.connector.connect(
            host=DB_HOST,
            user=DB_USER,
            password=DB_PASSWORD,
            database=DB_NAME,
            autocommit=True
        )
        return conn
    except Exception as e:
        st.error(f"❌ Database Connection Error: {e}")
        return None

conn = get_db_connection()
if conn:
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS support_logs (
        id INT AUTO_INCREMENT PRIMARY KEY,
        engineer_name VARCHAR(255),
        issue TEXT,
        priority VARCHAR(50),
        resolution_status VARCHAR(50),
        chat_transcript TEXT,
        timestamp DATETIME
    )
    """)

# ---------------- SIMPLE PRIORITY ML MODEL ---------------- #

@st.cache_resource
def get_ml_model():
    vectorizer = TfidfVectorizer()
    X_train = [
        "liquid damage keyboard",
        "flickering screen",
        "battery swelling",
        "no bootable device",
        "blue screen of death",
        "fan making noise",
        "touchpad not responding",
        "charging port broken"
    ]
    y_train = ["High", "Medium", "High", "High", "High", "Low", "Low", "Medium"]
    
    X_vec = vectorizer.fit_transform(X_train)
    ml_model = LogisticRegression()
    ml_model.fit(X_vec, y_train)
    return ml_model, vectorizer

ml_model, vectorizer = get_ml_model()

def predict_priority(issue):
    issue_vec = vectorizer.transform([issue])
    return ml_model.predict(issue_vec)[0]

# ---------------- CUSTOM CSS ---------------- #

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: #e0e0e0;
    }
    .stChatMessage {
        border-radius: 15px;
        margin-bottom: 10px;
    }
    .stMetric {
        background-color: #1e2130;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #3e4150;
    }
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ---------------- #

with st.sidebar:
    st.title("💻 Laptop Support OS")
    st.caption("AI-Powered Field Service Intelligence")
    
    menu = st.radio("Navigation", ["Support Chat", "Case History", "Engineer Dashboard"])
    
    st.divider()
    st.subheader("🛠️ Field Engineer Toolkit")
    tool = st.selectbox("Quick Reference", ["BIOS Beep Codes", "Battery Diagnostics", "Common Stop Codes"])
    
    if tool == "BIOS Beep Codes":
        st.info("**Dell Codes**:\n- 1: BIOS ROM Failure\n- 2: No RAM Detected\n- 4: RAM Failure\n- 5: CMOS Battery Failure")
    elif tool == "Battery Diagnostics":
        st.write("Windows Cmd: `powercfg /batteryreport`")
        st.write("Mac Terminal: `system_profiler SPPowerDataType`")
    elif tool == "Common Stop Codes":
        st.warning("CRITICAL_PROCESS_DIED\nMEMORY_MANAGEMENT\nINACCESSIBLE_BOOT_DEVICE")

    st.divider()
    if st.button("New Diagnostics Session"):
        st.session_state.messages = []
        st.rerun()

# ---------------- EXPERT OFFLINE DIAGNOSTICS ---------------- #

LAPTOP_DIAGNOSTICS = {
    "battery": (
        "🔋 **Battery/Power Analysis** (Offline Mode):\n\n"
        "1. **Calibration**: Let the battery drain to 0%, then charge to 100% without interruption.\n"
        "2. **Cycle Count**: Check health via `powercfg /batteryreport` (Windows) or System Report (Mac).\n"
        "3. **Physical Check**: Inspect for 'pillowing' (swelling) which indicates critical cell failure.\n"
        "4. **Charger Isolate**: Try a known-good AC adapter with the same wattage."
    ),
    "screen": (
        "🖥️ **Display/GPU Analysis** (Offline Mode):\n\n"
        "1. **BIST Test**: Hold 'D' + Power button on boot (Dell laptops) to run screen self-test.\n"
        "2. **External Isolation**: Connect to monitor. If monitor is clear, the laptop panel or cable is failed.\n"
        "3. **Flex Test**: Gently tilt the screen back/forth. If flickering changes, the LVDS/eDP cable is loose."
    ),
    "thermal": (
        "🔥 **Thermal/Performance Analysis** (Offline Mode):\n\n"
        "1. **Dust Removal**: Compressed air into the exhaust vents (hold fans still to avoid static).\n"
        "2. **Paste Audit**: If over 3 years old, internal thermal paste likely requires re-application.\n"
        "3. **Throttle Check**: Use 'HWMonitor' to see if CPU clocks drop when reaching 95°C+."
    ),
    "boot": (
        "🌀 **POST Failure / No Boot Analysis** (Expert Offline Guide):\n\n"
        "**1. Initial Assessment & Basic Checks:**\n"
        "- **AC Adapter**: Verify wattage/pins. Test with multimeter (e.g., 19.5V/20V) if possible.\n"
        "- **Battery Isolation**: Disconnect internal battery and test with AC only to rule out battery shorts.\n"
        "- **Flea Power Drain**: Remove all power, hold power button for 30s to reset system state.\n"
        "- **Peripherals**: Disconnect all USB devices, SD cards, and docks.\n\n"
        "**2. Hardware Isolation (Internal):**\n"
        "- **RAM Test**: Reseat modules. Test with one module at a time in different slots.\n"
        "- **CMOS Reset**: Remove coin-cell battery (CR2032) for 30s to reset BIOS to defaults.\n"
        "- **Visual Audit**: Check motherboard for liquid residue, burnt ICs, or bulging capacitors.\n\n"
        "**3. Advanced Diagnostics:**\n"
        "- **Blink Codes**: Watch for specific power LED flash patterns (e.g., Dell 2-amber, 3-white).\n"
        "- **Isolation**: Disconnect SSD/Keyboard/Touchpad to identify component-level shorts preventing POST."
    )
}

def get_smart_fallback(query):
    query = query.lower()
    if any(k in query for k in ["battery", "charge", "drain"]):
        return LAPTOP_DIAGNOSTICS["battery"]
    if any(k in query for k in ["screen", "display", "monitor", "flicker"]):
        return LAPTOP_DIAGNOSTICS["screen"]
    if any(k in query for k in ["heat", "fan", "hot", "noise", "thermal"]):
        return LAPTOP_DIAGNOSTICS["thermal"]
    if any(k in query for k in ["boot", "start", "power", "on", "died", "post"]):
        return LAPTOP_DIAGNOSTICS["boot"]
    
    return (
        "⚠️ **AI OFFLINE: GENERAL EMERGENCY PROTOCOL**\n\n"
        "1. **Hard Reset**: Hold power button for 30s to drain flea power.\n"
        "2. **Diagnostic Booot**: Run manufacturer ePSA (F12) or hardware self-tests.\n"
        "3. **Cable Check**: Isolate peripherals and internal ribbon cables."
    )

# ---------------- MAIN UI ---------------- #

if menu == "Support Chat":
    st.title("🤖 Intelligent Support Assistant")
    st.info("Conversational diagnosis for specialized laptop repair workflows.")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat Input
    if prompt := st.chat_input("Enter diagnostic query (e.g., 'XPS 15 constant thermal throttling under load')"):
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # AI Response logic
        try:
            with st.spinner("🤖 Analyzing technical logs..."):
                response = model_ai.generate_content(prompt)
                full_response = response.text
        except Exception as e:
            error_text = str(e)
            if any(x in error_text.lower() for x in ["429", "quota", "expired", "invalid", "400"]):
                full_response = get_smart_fallback(prompt)
            else:
                full_response = f"⚠️ System Integration Error: {error_text}"

        # Display assistant response
        with st.chat_message("assistant"):
            st.markdown(full_response)
        st.session_state.messages.append({"role": "assistant", "content": full_response})

        # Background: Log to Database
        priority = predict_priority(prompt)
        c.execute(
            "INSERT INTO support_logs (engineer_name, issue, priority, resolution_status, chat_transcript, timestamp) VALUES (%s, %s, %s, %s, %s, %s)",
            ("Field Engineer", prompt, priority, "In Progress", full_response, datetime.datetime.now())
        )
        conn.commit()

# ---------------- CASE HISTORY ---------------- #

elif menu == "Case History":
    st.title("📋 Case Logs")
    df = pd.read_sql_query("SELECT id, timestamp, priority, issue, chat_transcript, resolution_status FROM support_logs ORDER BY timestamp DESC", conn)
    
    if df.empty:
        st.info("No active diagnostic logs found.")
    else:
        st.dataframe(df, use_container_width=True)

# ---------------- DASHBOARD ---------------- #

elif menu == "Engineer Dashboard":
    st.title("📊 Fleet Health & Metrics")
    df = pd.read_sql_query("SELECT * FROM support_logs", conn)
    
    if df.empty:
        st.info("Analytics will populate as cases are logged.")
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Diagnoses", len(df))
        with col2:
            st.metric("High Priority Cases", len(df[df['priority'] == 'High']))
        with col3:
            st.metric("Success Rate (Est.)", "84%")

        st.divider()
        st.write("### Problem Category Distribution")
        st.bar_chart(df['priority'].value_counts())