import { Shell } from "./lib";

export const metadata = { title: "Team notes (Next.js)" };

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>
        <Shell>{children}</Shell>
      </body>
    </html>
  );
}
