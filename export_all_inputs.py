#!/usr/bin/env python
"""Export all input files using the exporter"""
import sys
sys.path.insert(0, 'src')
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(message)s')

from effortsharing.exports import dataexportcl

print("=" * 80)
print("EXPORTING ALL INPUT FILES AND DATA")
print("=" * 80)

try:
    # Initialize exporter
    exporter = dataexportcl(
        local_path="K:/Code/effort-sharing/data/output/",
        export_settings_file="K:/Code/effort-sharing/notebooks/DataExporters/export_settings.yml"
    )
    
    print(f"\nExports will be saved to:")
    print(f"  {exporter.savepath}")
    print()
    
    # ========== GLOBAL PATHWAY EXPORTS ==========
    print("\n" + "=" * 80)
    print("GLOBAL PATHWAY EXPORTS")
    print("=" * 80)
    
    exporter.global_default()
    print("[OK] Exported default pathways")
    
    exporter.global_all()
    print("[OK] Exported all pathways")
    
    exporter.negative_nonlulucf_emissions()
    print("[OK] Exported negative emissions pathways")
    
    # ========== INPUT DATA EXPORTS ==========
    print("\n" + "=" * 80)
    print("INPUT DATA EXPORTS")
    print("=" * 80)
    
    exporter.ndcdata()
    print("[OK] Exported NDC data")
    
    exporter.sspdata()
    print("[OK] Exported SSP data (Population, GDP)")
    
    exporter.emisdata()
    print("[OK] Exported historical emissions data")
    
    # ========== BUDGET EXPORTS ==========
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
    
    # ========== LIST EXPORTED FILES ==========
    print("\n" + "=" * 80)
    print("EXPORTED FILES SUMMARY")
    print("=" * 80)
    
    export_files = sorted(Path(exporter.savepath).glob("*.csv")) + \
                   sorted(Path(exporter.savepath).glob("*.nc"))
    
    print(f"\nTotal files exported: {len(export_files)}\n")
    
    # Group files by type
    global_pathways = [f for f in export_files if "emissionspathways" in f.name]
    input_data = [f for f in export_files if "inputdata" in f.name]
    budgets = [f for f in export_files if "CO2budgets" in f.name]
    other = [f for f in export_files if f not in global_pathways + input_data + budgets]
    
    if global_pathways:
        print("GLOBAL PATHWAY EXPORTS:")
        for f in global_pathways:
            print(f"  {f.name:<45} ({f.stat().st_size:>12,} bytes)")
    
    if input_data:
        print("\nINPUT DATA EXPORTS:")
        for f in input_data:
            print(f"  {f.name:<45} ({f.stat().st_size:>12,} bytes)")
    
    if budgets:
        print("\nBUDGET EXPORTS:")
        for f in budgets:
            print(f"  {f.name:<45} ({f.stat().st_size:>12,} bytes)")
    
    if other:
        print("\nOTHER FILES:")
        for f in other:
            print(f"  {f.name:<45} ({f.stat().st_size:>12,} bytes)")
    
    # Calculate total size
    total_size = sum(f.stat().st_size for f in export_files)
    print(f"\n{'Total size:':<45} {total_size:>12,} bytes")
    
    print("\n" + "=" * 80)
    print("SUCCESS! All input files and data have been exported")
    print("=" * 80)
    print(f"\nExports saved to: {exporter.savepath}")
    
except Exception as e:
    print(f"\n[ERROR] {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
