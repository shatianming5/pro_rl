import csv                                                                                                                                                                        
import sys                                                                                                                                                                        
from pathlib import Path                                                                                                                                                          
                                                                                                                                                                                
def main():                                                                                                                                                                       
    if len(sys.argv) != 2:                                                                                                                                                        
        print("Usage: python extract_headers.py <path-to-csv>")                                                                                                                   
        sys.exit(1)                                                                                                                                                               
                                                                                                                                                                                
    csv_path = Path(sys.argv[1]).expanduser()                                                                                                                                     
    if not csv_path.is_file():                                                                                                                                                    
        print(f"CSV file not found: {csv_path}")                                                                                                                                  
        sys.exit(1)                                                                                                                                                               
                                                                                                                                                                                
    with csv_path.open(newline="", encoding="utf-8-sig") as f:                                                                                                                    
        reader = csv.reader(f)                                                                                                                                                    
        try:                                                                                                                                                                      
            headers = next(reader)                                                                                                                                                
        except StopIteration:                                                                                                                                                     
            print("CSV is empty.")                                                                                                                                                
            sys.exit(1)                                                                                                                                                           
                                                                                                                                                                                
    print("Column names:")                                                                                                                                                        
    for col in headers:                                                                                                                                                           
        print(col)                                                                                                                                                                
                                                                                                                                                                                
if __name__ == "__main__":                                                                                                                                                        
    main()                                  