import numpy as np

def main():
  roi_names = {1: "V1", 2: "V2", 3: "V3", 4: "hV4", 5: "VO-1", 6: "VO-2",
             7: "PHC-1", 8: "PHC-2", 9: "LO-1", 10: "LO-2", 11: "TO-1", 12: "TO-2"}
  order = list(roi_names.values())

  print(f"ROIs: {order}")

if __name__ == "__main__":
  main()