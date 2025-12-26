# odoo_attendance_rag_OLLAMA
# Enhanced version with stronger prompt for reliable SQL generation new model used.
# local Ollama llama3.1:8b-instruct-q4_0 at http://localhost:11434
# Used CPU no GPU was involved

from langchain_community.utilities import SQLDatabase
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_ollama import ChatOllama
import getpass
import re

# ==================== Connection: local Ollama Llama 3.1 Instruct ====================
llm = ChatOllama(
    model="llama3.1:8b-instruct-q4_0",
    base_url="http://localhost:11434",
    temperature=0.0  
)

# ==================== Odoo DB connection ====================
print("\nEnter your Odoo 18 PostgreSQL credentials:")
db_user = input("User (default: odoo): ").strip() or "odoo"
db_pass = getpass.getpass("Password: ")
db_host = input("Host (default: localhost): ").strip() or "localhost"
db_port = input("Port (default: 5432): ").strip() or "5432"
db_name = input("Database name: ").strip()

db = SQLDatabase.from_uri(f"postgresql+psycopg2://{db_user}:{db_pass}@{db_host}:{db_port}/{db_name}")

try:
    print("Test connection →", db.run("SELECT name FROM hr_employee LIMIT 1"))
except Exception as e:
    print("DB failed:", e)
    exit(1)

# ==================== Prompt (with few-shot examples, types, rules) ====================
sql_prompt = PromptTemplate.from_template("""You are an expert PostgreSQL developer for Odoo 18 HR/Attendance module. Convert the natural language question to a SINGLE valid PostgreSQL SELECT query. Use only the given tables and columns. Output ONLY the SQL query—no explanations, no markdown, no extra text.

Schema (with types):
- hr_employee: id (integer), name (character varying)
- hr_attendance: id (integer), employee_id (integer), check_in (timestamp with time zone), check_out (timestamp with time zone)

Rules (MUST follow):
- Always JOIN on employee_id = id for attendance data.
- For dates: Use a.check_in::date = CURRENT_DATE for today; a.check_in::date >= CURRENT_DATE - INTERVAL '30 days' for last 30 days; date_trunc('month', a.check_in) = date_trunc('month', CURRENT_DATE) for this month.
- For times: ALWAYS use a.check_in::time > '09:00:00' for late (NEVER compare full timestamp directly to time string).
- For names: Use e.name ILIKE '%name%' (case-insensitive).
- Aggregates: Use COUNT(*) for counts, GROUP BY e.name when aggregating.
- Sort: ORDER BY a.check_in DESC for recent first.
- Safety: ONLY SELECT queries; no updates/deletes; limit to 50 rows if listing many.
- If no specific date, assume recent (last 30 days or today).

Few-shot examples:
Question: Who was late today?
SQL: SELECT e.name, a.check_in FROM hr_employee e JOIN hr_attendance a ON e.id = a.employee_id WHERE a.check_in::date = CURRENT_DATE AND a.check_in::time > '09:00:00' ORDER BY a.check_in DESC;

Question: Attendance data for Ronnie Hart
SQL: SELECT e.name, a.check_in, a.check_out FROM hr_employee e JOIN hr_attendance a ON e.id = a.employee_id WHERE e.name ILIKE '%Ronnie Hart%' ORDER BY a.check_in DESC LIMIT 20;

Question: Who was late this month?
SQL: SELECT e.name, COUNT(*) AS late_days FROM hr_employee e JOIN hr_attendance a ON e.id = a.employee_id WHERE date_trunc('month', a.check_in) = date_trunc('month', CURRENT_DATE) AND a.check_in::time > '09:00:00' GROUP BY e.name ORDER BY late_days DESC;

Question: Employees who haven't checked out today
SQL: SELECT e.name, a.check_in FROM hr_employee e JOIN hr_attendance a ON e.id = a.employee_id WHERE a.check_in::date = CURRENT_DATE AND a.check_out IS NULL ORDER BY a.check_in;

Question: {question}
SQL:""")

response_prompt = PromptTemplate.from_template("""Question: {question}
Results:
{results}

Respond in a short, friendly, natural way. If no results, say "No records found—everyone's on time!" or similar. List key details clearly.

Answer:""")

# ==================== Pure LCEL pipeline ====================
generate_sql = sql_prompt | llm | StrOutputParser()

def clean_sql(raw: str) -> str:
    sql = re.sub(r"```sql|```", "", raw, flags=re.IGNORECASE).strip()
    sql = sql.split(";", 1)[0].strip()
    
    # Auto-fix common mistakes (even though Instruct model rarely needs it)
    sql = re.sub(r"check_in\s*>\s*'09:00:00'", "check_in::time > '09:00:00'", sql)
    sql = re.sub(r"check_in\s*=\s*CURRENT_DATE", "check_in::date = CURRENT_DATE", sql)
    
    if not sql.lower().startswith("select"):
        raise ValueError("Not a SELECT query")
    return sql + (";" if not sql.endswith(";") else "")

clean_sql_chain = generate_sql | RunnableLambda(clean_sql)
execute = RunnableLambda(lambda sql: db.run(sql))

def fmt(results):
    return "No records found." if not results else "\n".join(map(str, results))

answer_chain = (
    {"question": RunnablePassthrough(), "results": fmt}
    | response_prompt
    | llm
    | StrOutputParser()
)

full_chain = (
    {"question": RunnablePassthrough()}
    | RunnableLambda(lambda x: {**x, "sql": clean_sql_chain.invoke(x)})
    | RunnableLambda(lambda x: {**x, "raw": execute.invoke(x["sql"])})
    | RunnableLambda(lambda x: {**x, "results": fmt(x["raw"])})
    | answer_chain
)

# ==================== Simple ask function ====================
def ask(q):
    print(f"\nYou: {q}")
    try:
        sql = clean_sql_chain.invoke({"question": q})
        print(f"SQL → {sql}")
        answer = full_chain.invoke({"question": q})
        print(f"Answer: {answer}\n")
    except Exception as e:
        print(f"Error: {e}\n")

# ==================== Run ====================
if __name__ == "__main__":
    print("\nOdoo Attendance Assistant → using llama3.1:8b-instruct-q4_0")
    print("Examples: Who was late today? | Attendance data for Ronnie Hart | Who hasn't checked out yet?\n")
    while True:
        q = input("Ask: ").strip()
        if q.lower() in ["quit", "exit", "q", "bye"]:
            print("Bye!")
            break
        if q:
            ask(q)