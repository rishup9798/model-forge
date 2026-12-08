import "./globals.css";
import ActivityBar from "./activitybar";

export const viewport = {
  width: "device-width",
  initialScale: 1,
  maximumScale: 5,
};

export const metadata = {
  title: "Model Forge — Automated Data Preprocessing & ML Studio",
  description: "Audit data quality, eliminate leakage, engineer features, and forge production-ready ML preprocessing pipelines with AI.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap"
          rel="stylesheet"
        />
      </head>
      <body>
        {children}
        <ActivityBar />
      </body>
    </html>
  );
}
