import sys
try:
    from fer import FER
    detector = FER(mtcnn=False)
    print("FER loaded successfully")
    print(dir(detector))
except ImportError as e:
    print(f"Failed to load FER: {e}")
except Exception as e:
    print(f"Error: {e}")
