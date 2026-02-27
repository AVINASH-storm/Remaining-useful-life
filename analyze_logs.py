#!/usr/bin/env python3
"""
Log Analysis Script for RULEnsemble Testing
Analyzes test results and provides debugging insights
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

class LogAnalyzer:
    """Analyzes test logs and provides debugging insights"""
    
    def __init__(self):
        self.analysis_results = {}
        
    def analyze_file(self, file_path: str) -> Dict[str, Any]:
        """Analyze a specific log file"""
        if not Path(file_path).exists():
            return {"error": f"File not found: {file_path}"}
        
        try:
            if file_path.endswith('.json'):
                return self._analyze_json_file(file_path)
            elif file_path.endswith('.log'):
                return self._analyze_log_file(file_path)
            else:
                return {"error": f"Unsupported file type: {file_path}"}
        except Exception as e:
            return {"error": f"Analysis failed: {str(e)}"}
    
    def _analyze_json_file(self, file_path: str) -> Dict[str, Any]:
        """Analyze JSON test results"""
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        analysis = {
            'file_type': 'JSON',
            'file_path': file_path,
            'timestamp': datetime.now().isoformat()
        }
        
        if 'validation_summary' in data:
            # Final validation report
            summary = data['validation_summary']
            analysis.update({
                'type': 'Final Validation Report',
                'total_tests': summary['total_tests'],
                'passed_tests': summary['passed_tests'],
                'failed_tests': summary['failed_tests'],
                'success_rate': summary['success_rate'],
                'overall_status': summary['status']
            })
            
            # Analyze failed tests
            failed_tests = [r for r in data['detailed_results'] if not r['passed']]
            if failed_tests:
                analysis['failed_test_details'] = failed_tests
                analysis['failure_patterns'] = self._identify_failure_patterns(failed_tests)
        
        elif 'summary' in data:
            # API test results
            summary = data['summary']
            analysis.update({
                'type': 'API Test Results',
                'total_tests': summary['total_tests'],
                'passed_tests': summary['passed'],
                'failed_tests': summary['failed'],
                'success_rate': summary['success_rate']
            })
            
            # Analyze API failures
            failed_tests = {name: result for name, result in data.items() 
                          if isinstance(result, dict) and not result.get('passed', True)}
            if failed_tests:
                analysis['failed_api_calls'] = failed_tests
        
        else:
            # Generic JSON analysis
            analysis['type'] = 'Generic JSON Results'
            analysis['keys'] = list(data.keys())
        
        return analysis
    
    def _analyze_log_file(self, file_path: str) -> Dict[str, Any]:
        """Analyze text log files"""
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        analysis = {
            'file_type': 'Log',
            'file_path': file_path,
            'timestamp': datetime.now().isoformat(),
            'total_lines': len(lines)
        }
        
        # Count different log levels
        log_levels = {'INFO': 0, 'ERROR': 0, 'WARNING': 0, 'DEBUG': 0}
        failures = []
        successes = []
        
        for line in lines:
            line_upper = line.upper()
            for level in log_levels:
                if level in line_upper:
                    log_levels[level] += 1
            
            # Extract test results
            if 'PASS' in line_upper or '✓' in line:
                successes.append(line.strip())
            elif 'FAIL' in line_upper or '❌' in line or 'ERROR' in line_upper:
                failures.append(line.strip())
        
        analysis.update({
            'log_levels': log_levels,
            'success_count': len(successes),
            'failure_count': len(failures),
            'success_rate': len(successes) / (len(successes) + len(failures)) * 100 if (len(successes) + len(failures)) > 0 else 0,
            'recent_failures': failures[-5:],  # Last 5 failures
            'recent_successes': successes[-5:]   # Last 5 successes
        })
        
        # Identify error patterns
        if failures:
            analysis['error_patterns'] = self._identify_error_patterns(failures)
        
        return analysis
    
    def _identify_failure_patterns(self, failed_tests: List[Dict]) -> List[str]:
        """Identify common failure patterns"""
        patterns = []
        
        # Check for common error types
        error_keywords = {
            'Import Error': ['import', 'module'],
            'File Not Found': ['not found', 'missing', 'does not exist'],
            'Permission Error': ['permission', 'access denied'],
            'Memory Error': ['memory', 'out of memory'],
            'Network Error': ['connection', 'timeout', 'network'],
            'Prediction Error': ['predict', 'prediction'],
            'Model Loading Error': ['load', 'loading', 'ensemble']
        }
        
        for pattern_name, keywords in error_keywords.items():
            if any(keyword in str(failed_tests).lower() for keyword in keywords):
                patterns.append(pattern_name)
        
        return patterns
    
    def _identify_error_patterns(self, error_lines: List[str]) -> List[str]:
        """Identify patterns in error log lines"""
        patterns = []
        error_text = ' '.join(error_lines).lower()
        
        error_indicators = {
            'AttributeError': ['attribute', 'has no attribute'],
            'ImportError': ['import', 'module'],
            'FileNotFoundError': ['not found', 'no such file'],
            'TypeError': ['type', 'wrong type'],
            'ValueError': ['value', 'invalid value'],
            'ConnectionError': ['connection', 'network'],
            'TimeoutError': ['timeout', 'timed out'],
            'MemoryError': ['memory', 'out of memory'],
            'ValidationError': ['validation', 'invalid'],
            'PredictionError': ['prediction', 'predict']
        }
        
        for error_type, keywords in error_indicators.items():
            if any(keyword in error_text for keyword in keywords):
                patterns.append(error_type)
        
        return patterns
    
    def generate_summary_report(self, analysis_results: Dict[str, Any]) -> str:
        """Generate a human-readable summary report"""
        report = []
        report.append("=" * 60)
        report.append("LOG ANALYSIS SUMMARY")
        report.append("=" * 60)
        
        for file_path, analysis in analysis_results.items():
            if 'error' in analysis:
                report.append(f"\n❌ {file_path}: {analysis['error']}")
                continue
            
            report.append(f"\n📁 File: {file_path}")
            report.append(f"   Type: {analysis.get('type', 'Unknown')}")
            
            if analysis.get('file_type') == 'JSON':
                if 'total_tests' in analysis:
                    report.append(f"   Tests: {analysis.get('total_tests', 'N/A')}")
                    report.append(f"   Passed: {analysis.get('passed_tests', 'N/A')}")
                    report.append(f"   Failed: {analysis.get('failed_tests', 'N/A')}")
                    report.append(f"   Success Rate: {analysis.get('success_rate', 0):.1f}%")
                    if 'overall_status' in analysis:
                        report.append(f"   Overall Status: {analysis['overall_status']}")
                
                if 'failure_patterns' in analysis and analysis['failure_patterns']:
                    report.append(f"   Failure Patterns: {', '.join(analysis['failure_patterns'])}")
            
            elif analysis.get('file_type') == 'Log':
                report.append(f"   Total Lines: {analysis['total_lines']}")
                report.append(f"   Success Rate: {analysis['success_rate']:.1f}%")
                report.append(f"   Error Levels: {analysis['log_levels']}")
                
                if 'error_patterns' in analysis and analysis['error_patterns']:
                    report.append(f"   Error Patterns: {', '.join(analysis['error_patterns'])}")
                
                if analysis['recent_failures']:
                    report.append(f"   Recent Failures: {len(analysis['recent_failures'])}")
        
        return "\n".join(report)
    
    def run_full_analysis(self) -> Dict[str, Any]:
        """Run analysis on all available test result files"""
        result_files = [
            'final_validation_report.json',
            'ensemble_test_results.json',
            'api_test_results.json',
            'ensemble_test_results.log'
        ]
        
        all_results = {}
        
        for file_path in result_files:
            if Path(file_path).exists():
                all_results[file_path] = self.analyze_file(file_path)
                print(f"✅ Analyzed: {file_path}")
            else:
                print(f"⚠️  File not found: {file_path}")
        
        # Generate summary
        summary = self.generate_summary_report(all_results)
        print(summary)
        
        # Save analysis results
        analysis_file = 'log_analysis_results.json'
        with open(analysis_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        print(f"\n📊 Detailed analysis saved to: {analysis_file}")
        
        return all_results

def main():
    """Main function to run log analysis"""
    print("=" * 60)
    print("LOG ANALYSIS FOR RULENSEMBLE TESTING")
    print("=" * 60)
    
    analyzer = LogAnalyzer()
    
    # Check if running with specific file
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        print(f"Analyzing specific file: {file_path}")
        analysis = analyzer.analyze_file(file_path)
        print(json.dumps(analysis, indent=2))
    else:
        # Run full analysis
        print("Running full analysis of all test result files...")
        results = analyzer.run_full_analysis()
        
        # Provide recommendations based on analysis
        print("\n" + "=" * 60)
        print("RECOMMENDATIONS")
        print("=" * 60)
        
        failed_tests = []
        error_patterns = []
        
        for file_path, analysis in results.items():
            if 'failed_tests' in analysis and analysis['failed_tests'] > 0:
                failed_tests.extend(analysis.get('failed_test_details', []))
            
            if 'error_patterns' in analysis:
                error_patterns.extend(analysis['error_patterns'])
            if 'failure_patterns' in analysis:
                error_patterns.extend(analysis['failure_patterns'])
        
        # Generate recommendations
        if not failed_tests and not error_patterns:
            print("🎉 All tests passed! No recommendations needed.")
        else:
            if 'Import Error' in error_patterns:
                print("🔧 Check Python environment and dependencies")
                print("   Run: pip install -r requirements.txt")
            
            if 'File Not Found' in error_patterns:
                print("🔧 Verify model files exist in correct locations")
                print("   Check: models/ensemble/ensemble_FD001/")
            
            if 'Prediction Error' in error_patterns:
                print("🔧 Review ensemble prediction logic and data preprocessing")
                print("   Check input data format and required columns")
            
            if 'Model Loading Error' in error_patterns:
                print("🔧 Verify model files are not corrupted")
                print("   Re-train models if necessary")
            
            if 'Memory Error' in error_patterns:
                print("🔧 Optimize memory usage")
                print("   Reduce batch sizes or use smaller test datasets")
            
            if 'Connection Error' in error_patterns:
                print("🔧 Check API server status")
                print("   Ensure server is running on correct port")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())