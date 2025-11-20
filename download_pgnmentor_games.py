"""
Download games from PGN Mentor - a free database of quality chess games.
"""

import requests
import os


def download_pgnmentor_database():
    """
    Download games from PGN Mentor's free database.
    These are curated, high-quality games.
    """
    print("="*70)
    print("DOWNLOADING REAL CHESS DATABASE")
    print("="*70)
    print("Source: pgnmentor.com (free chess database)")
    print("Quality: Curated master games\n")
    
    # PGN Mentor has free databases
    # Let's download a collection of master games
    databases = [
        {
            'name': 'World Champions',
            'url': 'https://www.pgnmentor.com/files/WorldChampions.zip',
            'file': 'WorldChampions.zip'
        }
    ]
    
    # Alternative: Use a direct PGN link
    # Try FICS (Free Internet Chess Server) games database
    url = "http://ficsgames.org/download/pgn/ficsgamesdb_2024_standard2000_nomovetimes_1712208.pgn"
    output_file = "master_games_1000.pgn"
    
    print(f"Downloading from FICS Games Database...")
    print(f"URL: {url}")
    print("This may take a few minutes...\n")
    
    try:
        response = requests.get(url, stream=True, timeout=60)
        
        if response.status_code == 200:
            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0
            
            with open(output_file, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size:
                            percent = (downloaded / total_size) * 100
                            print(f"\rDownload progress: {percent:.1f}%", end='')
            
            print(f"\n\n✓ Downloaded successfully!")
            print(f"✓ Saved to: {output_file}")
            
            # Check file size
            size_mb = os.path.getsize(output_file) / (1024 * 1024)
            print(f"✓ File size: {size_mb:.1f} MB")
            
            return output_file
            
        else:
            print(f"✗ Failed (HTTP {response.status_code})")
            return None
            
    except Exception as e:
        print(f"✗ Error: {e}")
        return None


if __name__ == '__main__':
    result = download_pgnmentor_database()
    
    if result:
        print("\n🎉 Database downloaded!")
        print("\nNext step:")
        print("  python train_with_1000_games.py")
    else:
        print("\n❌ Download failed.")
        print("Let me create a curated database from famous games instead...")

