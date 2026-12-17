# Power BI reporting

Open `DispatchFlow.pbip` in Power BI Desktop and select Refresh on the Home ribbon. The project includes a compressed aggregate data snapshot within its semantic model, requiring no local database path. The two report pages show business trends, entity-level measures and daily ranking. The separate SQL export workflow below can be used to inspect or regenerate the source aggregates. The embedded fact snapshot aggregates observed taxi trips by day and pickup zone.

Run `python powerbi/export.py` from the repository root with the project environment activated.

Import Fact.csv, Entity.csv and DailyRank.csv from powerbi/output. Set event_date to Date and entity_id to matching types. Create the Date table from measures.dax and mark it as a date table. Relate Date[Date] and Entity[entity_id] to both fact tables using single-direction one-to-many relationships. Create each DAX measure individually.

Overview: daily volume line chart, zone comparison bar chart, and a table of trip volume, weighted mean duration and distance. Operations: detail table with daily_rank and trailing_7_observed_days (seven observed dates per entity). Model evaluation and dispatch simulation results remain available in reports/replay.json and reports/evaluation.json. Trip duration measures observed taxi trips; courier pickup ETA is a separate simulation metric.

SQL queries execute against the existing database. Exports are ignored by Git.
