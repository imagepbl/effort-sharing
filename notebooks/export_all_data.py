from effortsharing.exports import dataexportcl

# Initialize the exporter
exporter = dataexportcl(
    local_path="K:/Code/effort-sharing/data/output/",
    export_settings_file="K:/Code/effort-sharing/notebooks/DataExporters/export_settings.yml"
)

print("=" * 80)
print("EXPORTING ALL INPUT FILES AND DATA")
print("=" * 80)
print(f"\nExports will be saved to:\n  {exporter.savepath}\n")

# Global pathway exports
print("=" * 80)
print("GLOBAL PATHWAY EXPORTS")
print("=" * 80)
exporter.global_default()
print("[OK] Exported default pathways")

exporter.global_all()
print("[OK] Exported all pathways")

exporter.negative_nonlulucf_emissions()
print("[OK] Exported negative non-LULUCF emissions pathways")

# Input data exports
print("\n" + "=" * 80)
print("INPUT DATA EXPORTS")
print("=" * 80)
exporter.ndcdata()
print("[OK] Exported NDC data")

exporter.sspdata()
print("[OK] Exported SSP data (Population, GDP)")

exporter.emisdata()
print("[OK] Exported historical emissions data")

# Budget exports
print("\n" + "=" * 80)
print("BUDGET EXPORTS")
print("=" * 80)
exporter.budgets_key_variables(lulucf="incl")
print("[OK] Computed budget key variables (incl LULUCF)")

exporter.concat_co2budgets(lulucf="incl")
print("[OK] Exported CO2 budgets (incl LULUCF)")

exporter.budgets_key_variables(lulucf="excl")
print("[OK] Computed budget key variables (excl LULUCF)")

exporter.concat_co2budgets(lulucf="excl")
print("[OK] Exported CO2 budgets (excl LULUCF)")

print("\n" + "=" * 80)
print("SUCCESS! All input files and data have been exported")
print("=" * 80)
print(f"Exports saved to: {exporter.savepath}")
