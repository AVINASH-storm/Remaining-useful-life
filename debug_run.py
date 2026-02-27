
import sys
import traceback

print("Starting debug run...")
try:
    import demo_prediction
    print("Import successful. Running function...")
    demo_prediction.demo_prediction()
    print("Function completed.")
except Exception:
    print("EXCEPTION CAUGHT:")
    traceback.print_exc()
except SystemExit as e:
    print(f"SystemExit caught: {e}")
