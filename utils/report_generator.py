from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from io import BytesIO
import pandas as pd

class PDFReportGenerator:
    @staticmethod
    def build_pdf(df: pd.DataFrame, kpis: dict, warnings: list, recommendations: list, domain: str, executive_summary: str):
        """
        Generates a premium-quality business intelligence PDF report using ReportLab.
        Returns bytes of the generated PDF.
        """
        buffer = BytesIO()
        
        # Page size and setup
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=54,
            leftMargin=54,
            topMargin=54,
            bottomMargin=54
        )
        
        styles = getSampleStyleSheet()
        
        # Define modern styles
        primary_color = colors.HexColor("#6366F1")  # Slate Indigo
        secondary_color = colors.HexColor("#1E293B")  # Slate 800
        text_color = colors.HexColor("#334155")  # Slate 700
        accent_color = colors.HexColor("#F43F5E")  # Rose Accent
        
        # Modify existing styles to avoid conflicts
        styles['Normal'].textColor = text_color
        styles['Normal'].fontSize = 10
        styles['Normal'].leading = 14
        
        title_style = ParagraphStyle(
            'ReportTitle',
            parent=styles['Heading1'],
            fontSize=26,
            leading=30,
            textColor=primary_color,
            spaceAfter=8,
            fontName="Helvetica-Bold"
        )
        
        subtitle_style = ParagraphStyle(
            'ReportSubtitle',
            parent=styles['Normal'],
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#64748B"),
            spaceAfter=25
        )
        
        h1_style = ParagraphStyle(
            'SectionHeader',
            parent=styles['Heading2'],
            fontSize=16,
            leading=20,
            textColor=primary_color,
            spaceBefore=15,
            spaceAfter=10,
            fontName="Helvetica-Bold",
            keepWithNext=True
        )
        
        h2_style = ParagraphStyle(
            'SubSectionHeader',
            parent=styles['Heading3'],
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#1E293B"),
            spaceBefore=10,
            spaceAfter=6,
            fontName="Helvetica-Bold",
            keepWithNext=True
        )
        
        body_style = ParagraphStyle(
            'ReportBody',
            parent=styles['Normal'],
            spaceAfter=8
        )
        
        callout_style = ParagraphStyle(
            'CalloutText',
            parent=styles['Normal'],
            fontSize=10.5,
            leading=15,
            textColor=colors.HexColor("#1E293B"),
            backColor=colors.HexColor("#F1F5F9"),
            borderColor=colors.HexColor("#CBD5E1"),
            borderWidth=1,
            borderPadding=12,
            spaceAfter=15,
            borderRadius=8
        )

        elements = []
        
        # 1. HEADER SECTION (Page 1)
        elements.append(Paragraph("BUSINESS ANALYTICS AGENT", title_style))
        elements.append(Paragraph(f"Executive Intelligence Report & Strategic Plan • Domain: {domain.upper()}", subtitle_style))
        
        # Divider Line
        divider = Table([['']], colWidths=[504])
        divider.setStyle(TableStyle([
            ('LINEBELOW', (0,0), (-1,-1), 2.5, primary_color),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
        ]))
        elements.append(divider)
        elements.append(Spacer(1, 15))
        
        # 2. EXECUTIVE SUMMARY SECTION
        elements.append(Paragraph("Executive Summary", h1_style))
        # Format the AI output nicely, parsing paragraphs
        summary_clean = executive_summary.replace("### Executive Summary", "").replace("### Key Trends & Anomalies", "").replace("### Strategic Takeaway", "").strip()
        paragraphs = summary_clean.split("\n\n")
        for p in paragraphs:
            if p.strip():
                # Strip raw markdown symbols if any
                clean_p = p.replace("**", "").replace("*", "").replace("- ", "• ").strip()
                elements.append(Paragraph(clean_p, callout_style if "takeaway" in p.lower() or "recommendation" in p.lower() else body_style))
        
        elements.append(Spacer(1, 10))
        
        # 3. KEY PERFORMANCE INDICATORS (KPIs)
        elements.append(Paragraph("Key Performance Indicators (KPIs)", h1_style))
        
        # Prepare KPI table data
        kpi_data = [["KPI Metric Name", "Value", "Context / Definition", "Source Column"]]
        for name, info in kpis.items():
            kpi_data.append([
                name,
                info.get('format', str(info.get('value', ''))),
                info.get('desc', ''),
                info.get('column', '')
            ])
            
        kpi_table = Table(kpi_data, colWidths=[130, 80, 200, 94])
        kpi_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), secondary_color),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,0), 9.5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ('TOPPADDING', (0,0), (-1,-1), 6),
            ('ALIGN', (1,0), (1,-1), 'CENTER'),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
            ('FONTNAME', (0,1), (-1,-1), 'Helvetica'),
            ('FONTSIZE', (0,1), (-1,-1), 9),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
        ]))
        elements.append(kpi_table)
        elements.append(Spacer(1, 15))
        
        elements.append(PageBreak()) # Move to next page for recommendations & quality alerts
        
        # 4. STRATEGIC RECOMMENDATIONS (Page 2)
        elements.append(Paragraph("Strategic Recommendations", h1_style))
        elements.append(Paragraph("Actionable initiatives generated by the agent based on performance indicators:", body_style))
        elements.append(Spacer(1, 5))
        
        for idx, rec in enumerate(recommendations):
            rec_title = f"{idx+1}. {rec.get('title', 'Recommendation')}"
            elements.append(Paragraph(rec_title, h2_style))
            
            # Metadata block
            meta_text = f"<b>Domain:</b> {rec.get('domain', 'N/A')}  |  <b>Impact:</b> {rec.get('impact', 'N/A')}  |  <b>Ease:</b> {rec.get('ease', 'N/A')}"
            elements.append(Paragraph(meta_text, ParagraphStyle('Meta', parent=styles['Normal'], fontSize=8.5, textColor=colors.HexColor("#64748B"), spaceAfter=4)))
            
            # Recommendation details
            elements.append(Paragraph(rec.get('description', ''), body_style))
            
            # Action Step Callout
            action_step = f"<b>Action Step:</b> {rec.get('action_step', '')}"
            action_style = ParagraphStyle(
                'ActionCallout', 
                parent=styles['Normal'], 
                fontSize=9, 
                textColor=colors.HexColor("#0F172A"),
                backColor=colors.HexColor("#EEF2F6"),
                borderPadding=6, 
                spaceAfter=12,
                borderRadius=4
            )
            elements.append(Paragraph(action_step, action_style))
            
        elements.append(Spacer(1, 10))
        
        # 5. DATA HEALTH & PROFILE ALERTS
        elements.append(Paragraph("Data Quality & Profiling Report", h1_style))
        if warnings:
            elements.append(Paragraph("The profiling engine flagged the following observations regarding dataset quality:", body_style))
            warn_data = [["Column", "Issue Type", "Observation / Warning", "Severity"]]
            for w in warnings:
                warn_data.append([
                    w.get('column', 'Global'),
                    w.get('type', 'Warning'),
                    w.get('message', ''),
                    w.get('severity', 'Medium')
                ])
            warn_table = Table(warn_data, colWidths=[80, 100, 264, 60])
            
            # Color severity column appropriately
            t_style = TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#475569")),
                ('TEXTCOLOR', (0,0), (-1,0), colors.white),
                ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
                ('FONTSIZE', (0,0), (-1,0), 9),
                ('BOTTOMPADDING', (0,0), (-1,-1), 5),
                ('TOPPADDING', (0,0), (-1,-1), 5),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
                ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
                ('FONTSIZE', (0,1), (-1,-1), 8.5),
            ])
            
            # Apply styling to warn table
            warn_table.setStyle(t_style)
            elements.append(warn_table)
        else:
            elements.append(Paragraph("✔ <b>No Data Quality Alerts</b>: The dataset passed all automated quality checks. All features exhibit healthy distribution variance, no duplicate records were identified, and missing density is negligible.", body_style))
            
        # Footnote callback for page numbering
        def add_header_footer(canvas, doc):
            canvas.saveState()
            # Header
            canvas.setFont('Helvetica', 8)
            canvas.setFillColor(colors.HexColor("#94A3B8"))
            canvas.drawString(54, 750, "Business Analytics Agent - Confidential Executive Report")
            canvas.setStrokeColor(colors.HexColor("#E2E8F0"))
            canvas.setLineWidth(0.5)
            canvas.line(54, 742, 558, 742)
            
            # Footer
            canvas.line(54, 45, 558, 45)
            canvas.drawString(54, 32, "Automated Business Intelligence & Strategic Forecasting Engine")
            canvas.drawRightString(558, 32, f"Page {doc.page}")
            canvas.restoreState()
            
        doc.build(elements, onFirstPage=add_header_footer, onLaterPages=add_header_footer)
        
        pdf_val = buffer.getvalue()
        buffer.close()
        return pdf_val
