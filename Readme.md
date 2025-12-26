# Odoo Attendance RAG with Ollama

A robust Retrieval-Augmented Generation system for querying Odoo 18 HR/Attendance data using local Ollama LLM with reliable SQL generation.

## Overview

This tool provides natural language querying for Odoo 18 PostgreSQL databases using a local Ollama LLM instance. It translates natural language questions about employee attendance into PostgreSQL queries and returns human-readable responses.

## Features

- **Local LLM Integration**: Uses Ollama's `llama3.1:8b-instruct-q4_0` model
- **Secure Database Connection**: Credential-based PostgreSQL connection
- **Structured Query Generation**: Few-shot prompting with strict SQL formatting rules
- **Error Handling**: Input validation and error recovery
- **Interactive CLI**: Simple question/answer interface

## Prerequisites

### Software Requirements
- Python 3.8+
- PostgreSQL (Odoo 18 database)
- Ollama (with llama3.1:8b-instruct-q4_0 model)
- Required Python packages (see Installation)

### Odoo Database Schema
The tool expects the following Odoo 18 tables:
- `hr_employee`: `id` (integer), `name` (character varying)
- `hr_attendance`: `id` (integer), `employee_id` (integer), `check_in` (timestamp with time zone), `check_out` (timestamp with time zone)

## Installation

1. **Install Ollama and Model**
```bash
ollama pull llama3.1:8b-instruct-q4_0
```
2. Install Python Dependencies
```python
pip install langchain-community langchain-core langchain-ollama psycopg2-binary
```
3. Run the application
```bash
python odoo_attendance_rag.py
```
## Configuration
Database Connection
The application prompts for:

Database user (default: odoo)
Database password
Host (default: localhost)
Port (default: 5432)
Database name

LLM Configuration
Model: llama3.1:8b-instruct-q4_0
Temperature: 0.0 (deterministic output)

Base URL: http://localhost:11434

## Query Examples
Who was late today?
Attendance data for Ronnie Hart
Who was late this month?
Employees who haven't checked out today

## Architecture
1. SQL Generation Pipeline:
   User Question → Prompt Template → LLM → SQL Cleaning → Validated Query
3. Execution Pipeline:
   Validated Query → Database Execution → Result Formatting → Natural Language Response

## Key Functions
clean_sql(): Cleans and validates generated SQL
Removes markdown code blocks
Fixes common time/date comparison errors
Ensures only SELECT queries are executed
fmt(): Formats database results for display
ask(): Main query processing function

## Prompt Engineering
Schema Definition: Table and column specifications
Business Rules: Date filtering, time comparisons, naming conventions
Few-shot Examples: 5 example question/SQL pairs
Safety Constraints: Read-only queries, row limits

## Code Structure
1. Database Connection Setup
2. LLM Configuration (ChatOllama)
3. Prompt Templates (SQL generation & response formatting)
4. SQL Cleaning and Validation
5. LCEL Pipeline Construction
6. Interactive CLI Loop

## Error Handling
Database Connection Failed: Verify credentials and network access
Invalid SQL Generated: Model may need retraining or prompt adjustment
No Results Found: Returns friendly message "No records found—everyone's on time!"

**Safety Features**:
SQL injection prevention through query validation
Read-only operations (SELECT only)
Row limiting (default 50 rows)
Input sanitization

## Security Notes
Database credentials are requested at runtime and not stored
Only SELECT queries are permitted
Local LLM processing keeps sensitive data within your infrastructure
Review generated SQL before execution in production environments
