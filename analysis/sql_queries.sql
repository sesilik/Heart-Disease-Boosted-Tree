-- Count rows
SELECT COUNT(*) FROM heart_clean;

-- Average values
SELECT AVG(age), AVG(chol), AVG(trestbps)
FROM heart_clean;

-- Heart disease rate
SELECT target, COUNT(*) 
FROM heart_clean
GROUP BY target;

-- Correlation-like check
SELECT cp, AVG(target) AS heart_disease_rate
FROM heart_clean
GROUP BY cp;

