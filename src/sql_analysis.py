"""Part 4: simple SQL analysis using SQLite."""
import sqlite3, sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))
import pandas as pd
from config import CLEAN_FILE, REPORT_DIR

SQL_FILE = Path(__file__).resolve().parents[1] / "sql" / "credit_analysis.sql"
DB_FILE = REPORT_DIR / "credit_risk.db"

def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_FILE)
    con = sqlite3.connect(DB_FILE)
    df.to_sql("credit_applicants", con, if_exists="replace", index=False)
    queries = {
        "overall_default_rate": "SELECT COUNT(*) AS customers, AVG(default_flag) AS default_rate FROM credit_applicants;",
        "default_by_checking_status": "SELECT checking_status, COUNT(*) AS customers, AVG(default_flag) AS default_rate FROM credit_applicants GROUP BY checking_status ORDER BY default_rate DESC;",
        "default_by_housing": "SELECT housing, COUNT(*) AS customers, AVG(default_flag) AS default_rate FROM credit_applicants GROUP BY housing ORDER BY default_rate DESC;",
        "income_like_credit_amount": "SELECT checking_status, ROUND(AVG(credit_amount),2) AS avg_credit_amount FROM credit_applicants GROUP BY checking_status ORDER BY avg_credit_amount DESC;",
    }
    for name, q in queries.items():
        pd.read_sql_query(q, con).to_csv(REPORT_DIR / f"sql_{name}.csv", index=False)
    con.close()
    print("SQL analysis complete.")

if __name__ == "__main__": main()
