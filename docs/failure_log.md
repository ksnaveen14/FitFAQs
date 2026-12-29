# Failure log

| Query | Type | Cause | Status |
|-------|------|-------|--------|
| What's the suggested protein intake for a 70kg male, 60 years, who doesn't exercise? | Retrieval miss | Personal details diluted the query. Dense search drifted to elderly-diet and carbohydrate chunks. The short query "RDA protein 0.8 g/kg sedentary adults" retrieves a chunk containing 0.8 g/kg. The system refused, which was the safe outcome. | Open. Test query rewriting in P3. |
