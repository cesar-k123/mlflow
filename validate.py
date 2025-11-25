import sys
import os
import pandas as pd
import argparse

def str_to_bool(s):
    if isinstance(s, bool):
        return s
    return str(s).lower() in ("1","true","yes","y")

def main():
    # Support both legacy positional args and modern argparse flags.
    # Legacy: validate.py <log> <max_errors> <file_name> [treat_crlf_as_error]
    # New: validate.py --log --max-errors N --file FILE [--treat-crlf-as-error]
    if len(sys.argv) >= 2 and not sys.argv[1].startswith('-'):
        # legacy positional parsing
        if len(sys.argv) < 4:
            print("Usage: validate.py <log> <max_errors> <file_name> [treat_crlf_as_error]")
            sys.exit(2)
        log_flag = str_to_bool(sys.argv[1])
        try:
            max_errors = int(sys.argv[2])
        except Exception:
            max_errors = 1
        file_name = sys.argv[3]
        treat_crlf_as_error = False
        if len(sys.argv) >= 5:
            try:
                treat_crlf_as_error = str_to_bool(sys.argv[4])
            except Exception:
                treat_crlf_as_error = False
    else:
        parser = argparse.ArgumentParser(description='Validate CSV and detect carriage returns')
        parser.add_argument('--log', dest='log', action='store_true', help='Log artifact to MLflow')
        parser.add_argument('--no-log', dest='log', action='store_false', help='Do not log artifact to MLflow')
        parser.set_defaults(log=False)
        parser.add_argument('--max-errors', '-m', type=int, default=1, help='Maximum number of examples to report')
        parser.add_argument('--file', '-f', required=True, help='Path to CSV file')
        parser.add_argument('--treat-crlf-as-error', action='store_true', help='Treat CRLF line endings as an error')
        args = parser.parse_args()
        log_flag = bool(args.log)
        max_errors = int(args.max_errors)
        file_name = args.file
        treat_crlf_as_error = bool(args.treat_crlf_as_error)

    print(f"Validate: log={log_flag}, max_errors={max_errors}, file_name={file_name}")

    if not os.path.exists(file_name):
        print(f"ERROR: file not found: {file_name}")
        sys.exit(3)

    try:
        df = pd.read_csv(file_name)
    except Exception as e:
        print(f"ERROR reading CSV: {e}")
        sys.exit(4)

    report_lines = []
    report_lines.append(f"rows={len(df)}")
    report_lines.append(f"columns={list(df.columns)}")
    # simple null check
    null_counts = df.isnull().sum().to_dict()
    report_lines.append(f"null_counts={null_counts}")

    # Detect carriage returns in file and in dataframe values
    try:
        with open(file_name, 'rb') as f:
            raw = f.read()
        cr_count = raw.count(b'\r')
        crlf_count = raw.count(b"\r\n")
        lf_count = raw.count(b"\n")
        report_lines.append(f"file_cr_count={cr_count}")
        report_lines.append(f"file_crlf_count={crlf_count}")
        report_lines.append(f"file_lf_count={lf_count}")
    except Exception as e:
        report_lines.append(f"file_read_error={e}")

    # Find carriage returns inside string cells (embedded CR characters)
    try:
        cr_locations = []
        # Only check object (string) columns to avoid converting everything
        obj_cols = df.select_dtypes(include=['object']).columns.tolist()
        if obj_cols:
            # Use vectorized string contains to avoid deprecated applymap
            try:
                mask_df = df[obj_cols].apply(lambda col: col.astype(str).str.contains('\r', regex=False, na=False))
            except TypeError:
                # older pandas versions may not accept regex=False in this call
                mask_df = df[obj_cols].apply(lambda col: col.astype(str).str.contains('\r', na=False))
            stacked = mask_df.stack()
            for (idx, col), val in stacked.items():
                if val:
                    cr_locations.append((int(idx), col))
        report_lines.append(f"embedded_cr_locations_count={len(cr_locations)}")
        # add up to max_errors examples
        for i, (r, c) in enumerate(cr_locations[:max_errors]):
            report_lines.append(f"embedded_cr_example_{i}=row:{r},col:{c}")
    except Exception as e:
        report_lines.append(f"embedded_cr_check_error={e}")

    # Additionally, inspect raw file lines for embedded CRs vs CRLF terminators
    try:
        embedded_line_idxs = []
        crlf_line_idxs = []
        with open(file_name, 'rb') as f:
            lines = f.read().split(b'\n')
        for i, line in enumerate(lines):
            if b'\r' in line:
                if line.endswith(b'\r'):
                    # line ends with CR -> CRLF line ending
                    crlf_line_idxs.append(i+1)
                    # if there are other CRs before the trailing one, treat as embedded too
                    if line[:-1].find(b'\r') != -1:
                        embedded_line_idxs.append(i+1)
                else:
                    # CR present not at end -> embedded
                    embedded_line_idxs.append(i+1)

        report_lines.append(f"file_lines_with_embedded_cr_count={len(embedded_line_idxs)}")
        for i, ln in enumerate(embedded_line_idxs[:max_errors]):
            report_lines.append(f"file_embedded_cr_example_{i}=line:{ln}")

        report_lines.append(f"file_lines_with_crlf_count={len(crlf_line_idxs)}")
        for i, ln in enumerate(crlf_line_idxs[:max_errors]):
            report_lines.append(f"file_crlf_example_{i}=line:{ln}")

        # Report clean lines (no embedded CR and no CRLF issues)
        total_lines = len(lines)
        bad_lines_set = set(embedded_line_idxs) | set(crlf_line_idxs)
        clean_lines = [i for i in range(1, total_lines+1) if i not in bad_lines_set]
        report_lines.append(f"file_clean_lines_count={len(clean_lines)}")
        for i, ln in enumerate(clean_lines[:max_errors]):
            report_lines.append(f"file_clean_example_{i}=line:{ln}")

        if treat_crlf_as_error:
            report_lines.append(f"treat_crlf_as_error=True")
            report_lines.append(f"file_crlf_error_count={len(crlf_line_idxs)}")
            for i, ln in enumerate(crlf_line_idxs[:max_errors]):
                report_lines.append(f"file_crlf_error_example_{i}=line:{ln}")
    except Exception as e:
        report_lines.append(f"file_embedded_cr_check_error={e}")

    report_path = "validation_report.txt"
    with open(report_path, "w") as f:
        for l in report_lines:
            f.write(l + "\n")

    print("Validation complete. Report written to", report_path)
    if log_flag:
        try:
            import mlflow
            if mlflow.active_run() is not None:
                mlflow.log_artifact(report_path)
                print("Logged artifact to MLflow:", report_path)
            else:
                print("No active MLflow run found; skipping artifact log")
        except Exception as e:
            print("Could not log artifact to MLflow:", e)

    # Determine failing conditions and exit non-zero when requested
    # Fail codes: 5 = CRLF error (treat_crlf_as_error), 6 = embedded CRs (cells or lines), 7 = both
    crlf_error_count = 0
    embedded_cr_count = 0
    # extract counts from report_lines if available
    for l in report_lines:
        if l.startswith('file_crlf_error_count='):
            try:
                crlf_error_count = int(l.split('=', 1)[1])
            except Exception:
                crlf_error_count = 0
        if l.startswith('embedded_cr_locations_count='):
            try:
                embedded_cr_count = int(l.split('=', 1)[1])
            except Exception:
                embedded_cr_count = 0
    if treat_crlf_as_error and crlf_error_count > 0 and embedded_cr_count > 0:
        print(f"ERROR: CRLF lines ({crlf_error_count}) and embedded CRs ({embedded_cr_count}) found")
        sys.exit(7)
    if treat_crlf_as_error and crlf_error_count > 0:
        print(f"ERROR: CRLF lines found ({crlf_error_count})")
        sys.exit(5)
    if embedded_cr_count > 0:
        print(f"ERROR: Embedded CRs found in cells ({embedded_cr_count})")
        sys.exit(6)

if __name__ == '__main__':
    main()
