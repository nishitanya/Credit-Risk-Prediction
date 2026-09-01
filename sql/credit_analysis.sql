-- Simple credit-risk analysis queries used in the project.
-- SQLite table: credit_applicants

-- 1. Overall default rate
SELECT COUNT(*) AS customers,
       AVG(default_flag) AS default_rate
FROM credit_applicants;

-- 2. Default rate by checking-account status
SELECT checking_status,
       COUNT(*) AS customers,
       AVG(default_flag) AS default_rate
FROM credit_applicants
GROUP BY checking_status
ORDER BY default_rate DESC;

-- 3. Default rate by housing status
SELECT housing,
       COUNT(*) AS customers,
       AVG(default_flag) AS default_rate
FROM credit_applicants
GROUP BY housing
ORDER BY default_rate DESC;

-- 4. Average requested credit amount by checking status
SELECT checking_status,
       ROUND(AVG(credit_amount), 2) AS avg_credit_amount
FROM credit_applicants
GROUP BY checking_status
ORDER BY avg_credit_amount DESC;
