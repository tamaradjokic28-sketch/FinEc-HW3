"""
data_loader.py
==============
Data acquisition and preparation for Fama-French 5-factor analysis.
- S&P 500 constituents (tickers + GICS sectors) from Wikipedia (with fallback)
- Daily adjusted close prices from Yahoo Finance (2010+)
- Log returns expressed in percentages
- Fama-French 5-factor data (daily & monthly) from Ken French's library
- Momentum factor (daily & monthly) for Q10
- Everything cached to Parquet for fast reloads
"""

import os, io, zipfile, warnings, time, ssl, urllib.request
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cached_data")
os.makedirs(DATA_DIR, exist_ok=True)

# Create an unverified SSL context (needed on macOS with Python.org installer)
_SSL_CTX = ssl.create_default_context()
try:
    import certifi
    _SSL_CTX.load_verify_locations(certifi.where())
except Exception:
    _SSL_CTX.check_hostname = False
    _SSL_CTX.verify_mode = ssl.CERT_NONE


def _urlopen(url: str) -> bytes:
    """URL fetch with SSL workaround."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, context=_SSL_CTX, timeout=60) as resp:
        return resp.read()


# ---------------------------------------------------------------------------
# 1. S&P 500 constituents
# ---------------------------------------------------------------------------

def get_sp500_tickers() -> pd.DataFrame:
    """Return DataFrame with columns: Ticker, Company, Sector."""
    cache = os.path.join(DATA_DIR, "sp500_tickers.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)

    try:
        html = _urlopen("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies").decode()
        tables = pd.read_html(io.StringIO(html))
        df = tables[0][["Symbol", "Security", "GICS Sector"]].copy()
        df.columns = ["Ticker", "Company", "Sector"]
        df["Ticker"] = df["Ticker"].str.replace(".", "-", regex=False)
        df = df.reset_index(drop=True)
        df.to_parquet(cache)
        print(f"Scraped {len(df)} S&P 500 tickers from Wikipedia.")
        return df
    except Exception as e:
        print(f"Wikipedia scrape failed ({e}), using embedded fallback list.")
        return _fallback_sp500()


def _fallback_sp500() -> pd.DataFrame:
    """Hardcoded S&P 500 ticker list as fallback (sector-aware)."""
    # Representative set — includes every GICS sector
    tickers_data = [
        # Information Technology
        ("AAPL","Apple","Information Technology"),("MSFT","Microsoft","Information Technology"),
        ("NVDA","NVIDIA","Information Technology"),("AVGO","Broadcom","Information Technology"),
        ("ORCL","Oracle","Information Technology"),("CRM","Salesforce","Information Technology"),
        ("AMD","AMD","Information Technology"),("CSCO","Cisco","Information Technology"),
        ("ACN","Accenture","Information Technology"),("ADBE","Adobe","Information Technology"),
        ("IBM","IBM","Information Technology"),("TXN","Texas Instruments","Information Technology"),
        ("QCOM","Qualcomm","Information Technology"),("INTU","Intuit","Information Technology"),
        ("AMAT","Applied Materials","Information Technology"),("NOW","ServiceNow","Information Technology"),
        ("LRCX","Lam Research","Information Technology"),("MU","Micron","Information Technology"),
        ("ADI","Analog Devices","Information Technology"),("KLAC","KLA","Information Technology"),
        ("SNPS","Synopsys","Information Technology"),("CDNS","Cadence","Information Technology"),
        ("PANW","Palo Alto Networks","Information Technology"),("MCHP","Microchip","Information Technology"),
        ("MSI","Motorola Solutions","Information Technology"),("NXPI","NXP Semi","Information Technology"),
        ("FTNT","Fortinet","Information Technology"),("ON","ON Semi","Information Technology"),
        ("HPQ","HP","Information Technology"),("KEYS","Keysight","Information Technology"),
        ("CTSH","Cognizant","Information Technology"),("IT","Gartner","Information Technology"),
        ("GLW","Corning","Information Technology"),("HPE","HP Enterprise","Information Technology"),
        ("ZBRA","Zebra Technologies","Information Technology"),("TRMB","Trimble","Information Technology"),
        ("SWKS","Skyworks","Information Technology"),("TER","Teradyne","Information Technology"),
        ("AKAM","Akamai","Information Technology"),("JNPR","Juniper","Information Technology"),
        ("FFIV","F5","Information Technology"),("EPAM","EPAM","Information Technology"),
        ("NTAP","NetApp","Information Technology"),("TYL","Tyler Technologies","Information Technology"),
        ("VRSN","VeriSign","Information Technology"),
        # Health Care
        ("UNH","UnitedHealth","Health Care"),("JNJ","J&J","Health Care"),
        ("LLY","Eli Lilly","Health Care"),("ABBV","AbbVie","Health Care"),
        ("MRK","Merck","Health Care"),("TMO","Thermo Fisher","Health Care"),
        ("ABT","Abbott","Health Care"),("DHR","Danaher","Health Care"),
        ("PFE","Pfizer","Health Care"),("AMGN","Amgen","Health Care"),
        ("BMY","Bristol-Myers","Health Care"),("MDT","Medtronic","Health Care"),
        ("ISRG","Intuitive Surgical","Health Care"),("GILD","Gilead","Health Care"),
        ("SYK","Stryker","Health Care"),("VRTX","Vertex","Health Care"),
        ("REGN","Regeneron","Health Care"),("ELV","Elevance","Health Care"),
        ("CI","Cigna","Health Care"),("BDX","Becton Dickinson","Health Care"),
        ("ZTS","Zoetis","Health Care"),("BSX","Boston Scientific","Health Care"),
        ("HUM","Humana","Health Care"),("MCK","McKesson","Health Care"),
        ("EW","Edwards Lifesciences","Health Care"),("A","Agilent","Health Care"),
        ("IQV","IQVIA","Health Care"),("CNC","Centene","Health Care"),
        ("IDXX","IDEXX","Health Care"),("MTD","Mettler-Toledo","Health Care"),
        ("RMD","ResMed","Health Care"),("CAH","Cardinal Health","Health Care"),
        ("DXCM","DexCom","Health Care"),("BAX","Baxter","Health Care"),
        ("BIIB","Biogen","Health Care"),("ALGN","Align","Health Care"),
        ("MOH","Molina","Health Care"),("HOLX","Hologic","Health Care"),
        ("TECH","Bio-Techne","Health Care"),("VTRS","Viatris","Health Care"),
        ("HSIC","Henry Schein","Health Care"),("XRAY","Dentsply","Health Care"),
        ("CRL","Charles River","Health Care"),("CTLT","Catalent","Health Care"),
        # Financials
        ("BRK-B","Berkshire","Financials"),("JPM","JPMorgan","Financials"),
        ("V","Visa","Financials"),("MA","Mastercard","Financials"),
        ("BAC","Bank of America","Financials"),("WFC","Wells Fargo","Financials"),
        ("GS","Goldman Sachs","Financials"),("MS","Morgan Stanley","Financials"),
        ("SPGI","S&P Global","Financials"),("BLK","BlackRock","Financials"),
        ("AXP","American Express","Financials"),("C","Citigroup","Financials"),
        ("SCHW","Schwab","Financials"),("CB","Chubb","Financials"),
        ("PGR","Progressive","Financials"),("MMC","Marsh McLennan","Financials"),
        ("ICE","ICE","Financials"),("AON","Aon","Financials"),
        ("CME","CME Group","Financials"),("USB","US Bancorp","Financials"),
        ("MCO","Moody's","Financials"),("PNC","PNC","Financials"),
        ("TFC","Truist","Financials"),("AJG","Gallagher","Financials"),
        ("MET","MetLife","Financials"),("AIG","AIG","Financials"),
        ("AFL","Aflac","Financials"),("TRV","Travelers","Financials"),
        ("ALL","Allstate","Financials"),("BK","BNY Mellon","Financials"),
        ("PRU","Prudential","Financials"),("MSCI","MSCI","Financials"),
        ("FITB","Fifth Third","Financials"),("STT","State Street","Financials"),
        ("COF","Capital One","Financials"),("DFS","Discover","Financials"),
        ("HBAN","Huntington","Financials"),("RF","Regions","Financials"),
        ("CFG","Citizens","Financials"),("KEY","KeyCorp","Financials"),
        ("CINF","Cincinnati Fin","Financials"),("WRB","Berkley","Financials"),
        ("RJF","Raymond James","Financials"),("L","Loews","Financials"),
        ("NDAQ","Nasdaq","Financials"),("CBOE","Cboe","Financials"),
        # Consumer Discretionary
        ("AMZN","Amazon","Consumer Discretionary"),("TSLA","Tesla","Consumer Discretionary"),
        ("HD","Home Depot","Consumer Discretionary"),("MCD","McDonald's","Consumer Discretionary"),
        ("NKE","Nike","Consumer Discretionary"),("LOW","Lowe's","Consumer Discretionary"),
        ("SBUX","Starbucks","Consumer Discretionary"),("TJX","TJX","Consumer Discretionary"),
        ("BKNG","Booking","Consumer Discretionary"),("CMG","Chipotle","Consumer Discretionary"),
        ("MAR","Marriott","Consumer Discretionary"),("ORLY","O'Reilly","Consumer Discretionary"),
        ("AZO","AutoZone","Consumer Discretionary"),("DHI","DR Horton","Consumer Discretionary"),
        ("GM","GM","Consumer Discretionary"),("F","Ford","Consumer Discretionary"),
        ("ROST","Ross Stores","Consumer Discretionary"),("HLT","Hilton","Consumer Discretionary"),
        ("YUM","Yum Brands","Consumer Discretionary"),("LVS","Las Vegas Sands","Consumer Discretionary"),
        ("DARDEN","Darden","Consumer Discretionary"),("EBAY","eBay","Consumer Discretionary"),
        ("LEN","Lennar","Consumer Discretionary"),("PHM","PulteGroup","Consumer Discretionary"),
        ("GPC","Genuine Parts","Consumer Discretionary"),("POOL","Pool","Consumer Discretionary"),
        ("DPZ","Domino's","Consumer Discretionary"),("BBY","Best Buy","Consumer Discretionary"),
        ("APTV","Aptiv","Consumer Discretionary"),("MGM","MGM","Consumer Discretionary"),
        ("WYNN","Wynn","Consumer Discretionary"),("CCL","Carnival","Consumer Discretionary"),
        ("GRMN","Garmin","Consumer Discretionary"),("NVR","NVR","Consumer Discretionary"),
        ("ULTA","Ulta","Consumer Discretionary"),("DRI","Darden","Consumer Discretionary"),
        ("EXPE","Expedia","Consumer Discretionary"),("ETSY","Etsy","Consumer Discretionary"),
        # Communication Services
        ("GOOG","Alphabet A","Communication Services"),("GOOGL","Alphabet C","Communication Services"),
        ("META","Meta","Communication Services"),("DIS","Disney","Communication Services"),
        ("NFLX","Netflix","Communication Services"),("CMCSA","Comcast","Communication Services"),
        ("VZ","Verizon","Communication Services"),("T","AT&T","Communication Services"),
        ("TMUS","T-Mobile","Communication Services"),("CHTR","Charter","Communication Services"),
        ("ATVI","Activision","Communication Services"),("EA","EA","Communication Services"),
        ("TTWO","Take-Two","Communication Services"),("WBD","Warner Bros","Communication Services"),
        ("OMC","Omnicom","Communication Services"),("IPG","IPG","Communication Services"),
        ("MTCH","Match","Communication Services"),("LYV","Live Nation","Communication Services"),
        ("FOXA","Fox A","Communication Services"),("PARA","Paramount","Communication Services"),
        ("NWSA","News Corp","Communication Services"),
        # Consumer Staples
        ("PG","P&G","Consumer Staples"),("KO","Coca-Cola","Consumer Staples"),
        ("PEP","PepsiCo","Consumer Staples"),("COST","Costco","Consumer Staples"),
        ("WMT","Walmart","Consumer Staples"),("PM","Philip Morris","Consumer Staples"),
        ("MO","Altria","Consumer Staples"),("MDLZ","Mondelez","Consumer Staples"),
        ("CL","Colgate","Consumer Staples"),("EL","Estée Lauder","Consumer Staples"),
        ("GIS","General Mills","Consumer Staples"),("KMB","Kimberly-Clark","Consumer Staples"),
        ("SYY","Sysco","Consumer Staples"),("KHC","Kraft Heinz","Consumer Staples"),
        ("STZ","Constellation Brands","Consumer Staples"),("HSY","Hershey","Consumer Staples"),
        ("ADM","ADM","Consumer Staples"),("MKC","McCormick","Consumer Staples"),
        ("TSN","Tyson","Consumer Staples"),("K","Kellogg","Consumer Staples"),
        ("CAG","ConAgra","Consumer Staples"),("SJM","JM Smucker","Consumer Staples"),
        ("CLX","Clorox","Consumer Staples"),("CHD","Church & Dwight","Consumer Staples"),
        ("KR","Kroger","Consumer Staples"),("CPB","Campbell Soup","Consumer Staples"),
        ("BF-B","Brown-Forman","Consumer Staples"),("TAP","Molson Coors","Consumer Staples"),
        ("HRL","Hormel","Consumer Staples"),("LW","Lamb Weston","Consumer Staples"),
        # Industrials
        ("CAT","Caterpillar","Industrials"),("RTX","RTX","Industrials"),
        ("HON","Honeywell","Industrials"),("UPS","UPS","Industrials"),
        ("UNP","Union Pacific","Industrials"),("BA","Boeing","Industrials"),
        ("DE","Deere","Industrials"),("LMT","Lockheed","Industrials"),
        ("GE","GE","Industrials"),("MMM","3M","Industrials"),
        ("ADP","ADP","Industrials"),("ETN","Eaton","Industrials"),
        ("ITW","Illinois Tool Works","Industrials"),("WM","Waste Mgmt","Industrials"),
        ("EMR","Emerson","Industrials"),("NOC","Northrop","Industrials"),
        ("GD","General Dynamics","Industrials"),("CSX","CSX","Industrials"),
        ("NSC","Norfolk Southern","Industrials"),("FDX","FedEx","Industrials"),
        ("TT","Trane","Industrials"),("PCAR","PACCAR","Industrials"),
        ("CARR","Carrier","Industrials"),("PH","Parker-Hannifin","Industrials"),
        ("ROK","Rockwell","Industrials"),("OTIS","Otis","Industrials"),
        ("CTAS","Cintas","Industrials"),("AME","AMETEK","Industrials"),
        ("FAST","Fastenal","Industrials"),("PAYX","Paychex","Industrials"),
        ("RSG","Republic Services","Industrials"),("VRSK","Verisk","Industrials"),
        ("PWR","Quanta","Industrials"),("XYL","Xylem","Industrials"),
        ("DAL","Delta","Industrials"),("LUV","Southwest","Industrials"),
        ("UAL","United Airlines","Industrials"),("WAB","Westinghouse Air","Industrials"),
        ("SWK","Stanley B&D","Industrials"),("DOV","Dover","Industrials"),
        ("J","Jacobs","Industrials"),("MAS","Masco","Industrials"),
        ("IR","Ingersoll Rand","Industrials"),("CPRT","Copart","Industrials"),
        ("HUBB","Hubbell","Industrials"),
        # Energy
        ("XOM","Exxon","Energy"),("CVX","Chevron","Energy"),
        ("COP","ConocoPhillips","Energy"),("SLB","Schlumberger","Energy"),
        ("EOG","EOG Resources","Energy"),("MPC","Marathon Petroleum","Energy"),
        ("PXD","Pioneer","Energy"),("PSX","Phillips 66","Energy"),
        ("VLO","Valero","Energy"),("OKE","ONEOK","Energy"),
        ("WMB","Williams","Energy"),("HES","Hess","Energy"),
        ("HAL","Halliburton","Energy"),("DVN","Devon","Energy"),
        ("FANG","Diamondback","Energy"),("BKR","Baker Hughes","Energy"),
        ("CTRA","Coterra","Energy"),("OXY","Occidental","Energy"),
        ("APA","APA","Energy"),("MRO","Marathon Oil","Energy"),
        # Utilities
        ("NEE","NextEra","Utilities"),("DUK","Duke Energy","Utilities"),
        ("SO","Southern","Utilities"),("D","Dominion","Utilities"),
        ("AEP","AEP","Utilities"),("SRE","Sempra","Utilities"),
        ("EXC","Exelon","Utilities"),("XEL","Xcel","Utilities"),
        ("ED","ConEdison","Utilities"),("WEC","WEC Energy","Utilities"),
        ("ES","Eversource","Utilities"),("PEG","PSEG","Utilities"),
        ("AWK","American Water","Utilities"),("DTE","DTE Energy","Utilities"),
        ("EIX","Edison Intl","Utilities"),("FE","FirstEnergy","Utilities"),
        ("PPL","PPL","Utilities"),("AEE","Ameren","Utilities"),
        ("CMS","CMS Energy","Utilities"),("ATO","Atmos Energy","Utilities"),
        ("CNP","CenterPoint","Utilities"),("EVRG","Evergy","Utilities"),
        ("ETR","Entergy","Utilities"),("LNT","Alliant","Utilities"),
        ("PNW","Pinnacle West","Utilities"),("NI","NiSource","Utilities"),
        ("NRG","NRG Energy","Utilities"),
        # Real Estate
        ("PLD","Prologis","Real Estate"),("AMT","American Tower","Real Estate"),
        ("CCI","Crown Castle","Real Estate"),("EQIX","Equinix","Real Estate"),
        ("PSA","Public Storage","Real Estate"),("SPG","Simon Property","Real Estate"),
        ("O","Realty Income","Real Estate"),("WELL","Welltower","Real Estate"),
        ("DLR","Digital Realty","Real Estate"),("VICI","VICI","Real Estate"),
        ("ARE","Alexandria RE","Real Estate"),("AVB","AvalonBay","Real Estate"),
        ("EQR","Equity Residential","Real Estate"),("ESS","Essex Property","Real Estate"),
        ("MAA","Mid-America","Real Estate"),("UDR","UDR","Real Estate"),
        ("SBAC","SBA Comms","Real Estate"),("WY","Weyerhaeuser","Real Estate"),
        ("IRM","Iron Mountain","Real Estate"),("CBRE","CBRE","Real Estate"),
        ("CPT","Camden Property","Real Estate"),("REG","Regency Centers","Real Estate"),
        ("HST","Host Hotels","Real Estate"),("KIM","Kimco","Real Estate"),
        ("BXP","BXP","Real Estate"),("PEAK","Healthpeak","Real Estate"),
        ("VTR","Ventas","Real Estate"),("INVH","Invitation Homes","Real Estate"),
        # Materials
        ("LIN","Linde","Materials"),("APD","Air Products","Materials"),
        ("SHW","Sherwin-Williams","Materials"),("ECL","Ecolab","Materials"),
        ("NEM","Newmont","Materials"),("FCX","Freeport","Materials"),
        ("NUE","Nucor","Materials"),("VMC","Vulcan","Materials"),
        ("MLM","Martin Marietta","Materials"),("DOW","Dow","Materials"),
        ("DD","DuPont","Materials"),("PPG","PPG","Materials"),
        ("IFF","IFF","Materials"),("ALB","Albemarle","Materials"),
        ("CF","CF Industries","Materials"),("CTVA","Corteva","Materials"),
        ("EMN","Eastman","Materials"),("FMC","FMC","Materials"),
        ("CE","Celanese","Materials"),("MOS","Mosaic","Materials"),
        ("PKG","Packaging Corp","Materials"),("IP","Intl Paper","Materials"),
        ("BALL","Ball","Materials"),("AVY","Avery Dennison","Materials"),
        ("AMCR","Amcor","Materials"),("SEE","Sealed Air","Materials"),
    ]
    df = pd.DataFrame(tickers_data, columns=["Ticker", "Company", "Sector"])
    cache = os.path.join(DATA_DIR, "sp500_tickers.parquet")
    df.to_parquet(cache)
    print(f"Using fallback list: {len(df)} tickers.")
    return df


# ---------------------------------------------------------------------------
# 2. Daily adjusted close prices
# ---------------------------------------------------------------------------

def download_prices(tickers: list, start: str = "2010-01-01") -> pd.DataFrame:
    """Download daily adj close for a list of tickers from Yahoo Finance."""
    cache = os.path.join(DATA_DIR, "prices.parquet")
    if os.path.exists(cache):
        try:
            return pd.read_parquet(cache)
        except Exception as e:
            print(f"Cache read error: {e}. Re-downloading...")

    print(f"Downloading prices for {len(tickers)} tickers …")
    
    # Use a custom session with a standard browser User-Agent
    import requests
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    })

    # Use a smaller batch size to avoid instantaneous rate limit triggers
    batch_size = 10
    all_prices = []
    
    # Remove any duplicates just in case
    tickers = list(dict.fromkeys(tickers))
    
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        print(f"  Batch {i // batch_size + 1}/{(len(tickers) - 1) // batch_size + 1} "
              f"({len(batch)} tickers)")
              
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # threads=False prevents parallel requests within a batch
                data = yf.download(batch, start=start, auto_adjust=True,
                                   threads=False, progress=False, session=session)
                
                # Check for empty dataframe as a sign of complete failure/rate limit
                if data.empty:
                    print("  ⚠ Received empty DataFrame. Likely rate limited. Retrying...")
                    time.sleep(5 * (attempt + 1))
                    continue
                    
                if isinstance(data.columns, pd.MultiIndex):
                    prices = data["Close"]
                else:
                    prices = data[["Close"]]
                    prices.columns = batch
                all_prices.append(prices)
                break  # Successful fetch
            except Exception as e:
                print(f"  ⚠ Batch error attempt {attempt+1}: {e}")
                time.sleep(5 * (attempt + 1))
        
        # Add a sleep between batches to avoid overwhelming YFinance
        time.sleep(2)

    if not all_prices:
        raise RuntimeError("Failed to download any price data. You might be temporarily IP banned by Yahoo Finance.")

    # Combine along columns date index
    prices = pd.concat(all_prices, axis=1)
    # Drop tickers with too much missing data (>30 %)
    threshold = 0.7 * len(prices)
    prices = prices.dropna(axis=1, thresh=int(threshold))
    prices.to_parquet(cache)
    print(f"Saved prices for {prices.shape[1]} tickers.")
    return prices


# ---------------------------------------------------------------------------
# 3. Log returns in percentages
# ---------------------------------------------------------------------------

def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """100 * ln(P_t / P_{t-1})"""
    log_ret = 100.0 * np.log(prices / prices.shift(1))
    return log_ret.iloc[1:]  # drop first NaN row


# ---------------------------------------------------------------------------
# 4. Fama-French factors from Ken French's website
# ---------------------------------------------------------------------------

def _download_ff_csv(url: str) -> pd.DataFrame:
    """Download a zipped CSV from Ken French's data library."""
    raw_bytes = _urlopen(url)
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as z:
        fname = z.namelist()[0]
        raw = z.read(fname).decode("utf-8")

    lines = raw.strip().split("\n")
    data_lines = []
    header_found = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if header_found:
                break
            continue
        parts = stripped.split(",")
        if len(parts) >= 2:
            try:
                int(parts[0].strip())
                header_found = True
                data_lines.append(stripped)
            except ValueError:
                if header_found:
                    break
                continue

    csv_text = "\n".join(data_lines)
    df = pd.read_csv(io.StringIO(csv_text), header=None)
    return df


def get_ff5_daily() -> pd.DataFrame:
    """Fama-French 5 factors daily."""
    cache = os.path.join(DATA_DIR, "ff5_daily.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)

    url = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
           "ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip")
    df = _download_ff_csv(url)
    df.columns = ["Date", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m%d")
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.set_index("Date")
    df.to_parquet(cache)
    return df


def get_ff5_monthly() -> pd.DataFrame:
    """Fama-French 5 factors monthly."""
    cache = os.path.join(DATA_DIR, "ff5_monthly.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)

    url = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
           "ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip")
    df = _download_ff_csv(url)
    df.columns = ["Date", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    df["Date"] = pd.to_datetime(df["Date"].astype(str) + "01", format="%Y%m%d")
    df["Date"] = df["Date"] + pd.offsets.MonthEnd(0)
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.set_index("Date")
    df.to_parquet(cache)
    return df


def _download_ff_txt(url: str) -> pd.DataFrame:
    """Download a zipped TXT (space-delimited) from Ken French's data library."""
    raw_bytes = _urlopen(url)
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as z:
        fname = z.namelist()[0]
        raw = z.read(fname).decode("utf-8")

    lines = raw.strip().split("\n")
    data_lines = []
    header_found = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if header_found:
                break
            continue
        parts = stripped.split()
        if len(parts) >= 2:
            try:
                int(parts[0])
                header_found = True
                data_lines.append(parts)
            except ValueError:
                if header_found:
                    break
                continue

    df = pd.DataFrame(data_lines)
    # Convert all to numeric
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def get_momentum_daily() -> pd.DataFrame:
    """Momentum factor (MOM/UMD) daily."""
    cache = os.path.join(DATA_DIR, "mom_daily.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)

    url = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
           "ftp/F-F_Momentum_Factor_daily_TXT.zip")
    df = _download_ff_txt(url)
    df.columns = ["Date", "MOM"] + [f"_extra{i}" for i in range(df.shape[1] - 2)]
    df = df[["Date", "MOM"]].copy()
    df["Date"] = pd.to_datetime(df["Date"].astype(int).astype(str), format="%Y%m%d")
    df["MOM"] = pd.to_numeric(df["MOM"], errors="coerce")
    df = df.set_index("Date")
    df.to_parquet(cache)
    return df


def get_momentum_monthly() -> pd.DataFrame:
    """Momentum factor monthly."""
    cache = os.path.join(DATA_DIR, "mom_monthly.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)

    url = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
           "ftp/F-F_Momentum_Factor_TXT.zip")
    df = _download_ff_txt(url)
    df.columns = ["Date", "MOM"] + [f"_extra{i}" for i in range(df.shape[1] - 2)]
    df = df[["Date", "MOM"]].copy()
    df["Date"] = pd.to_datetime(df["Date"].astype(int).astype(str) + "01", format="%Y%m%d")
    df["Date"] = df["Date"] + pd.offsets.MonthEnd(0)
    df["MOM"] = pd.to_numeric(df["MOM"], errors="coerce")
    df = df.set_index("Date")
    df.to_parquet(cache)
    return df


# ---------------------------------------------------------------------------
# 5. Merge everything
# ---------------------------------------------------------------------------

def load_all_data(force_refresh: bool = False) -> dict:
    """
    Master loader. Returns dict with:
        ticker_info  : DataFrame (Ticker, Company, Sector)
        log_returns  : DataFrame  (date × tickers, in %)
        ff_daily     : DataFrame  (Mkt-RF, SMB, HML, RMW, CMA, RF)
        ff_monthly   : DataFrame
        mom_daily    : DataFrame  (MOM)
        mom_monthly  : DataFrame
        excess_daily : DataFrame  (date × tickers, excess log returns)
    """
    if force_refresh:
        import shutil
        if os.path.exists(DATA_DIR):
            shutil.rmtree(DATA_DIR)
        os.makedirs(DATA_DIR, exist_ok=True)

    ticker_info = get_sp500_tickers()
    tickers = ticker_info["Ticker"].tolist()

    prices = download_prices(tickers)
    log_returns = compute_log_returns(prices)

    ff_daily = get_ff5_daily()
    ff_monthly = get_ff5_monthly()
    mom_daily = get_momentum_daily()
    mom_monthly = get_momentum_monthly()

    # Align dates (ensure timezone naive for yfinance data)
    if log_returns.index.tz is not None:
        log_returns.index = log_returns.index.tz_localize(None)
        
    common_idx = log_returns.index.intersection(ff_daily.index)
    log_returns = log_returns.loc[common_idx]
    ff_daily = ff_daily.loc[common_idx]

    # Excess returns  (r_it - RF_t)
    excess_daily = log_returns.subtract(ff_daily["RF"], axis=0)

    return {
        "ticker_info": ticker_info,
        "log_returns": log_returns,
        "ff_daily": ff_daily,
        "ff_monthly": ff_monthly,
        "mom_daily": mom_daily,
        "mom_monthly": mom_monthly,
        "excess_daily": excess_daily,
    }


if __name__ == "__main__":
    data = load_all_data()
    for k, v in data.items():
        print(f"{k:16s}  shape={getattr(v, 'shape', 'N/A')}")
