import { useId, useState } from "react";
import { motion, useReducedMotion } from "motion/react";

interface CalibrationDiscProps {
  size: number;
}

export function CalibrationDisc({ size }: CalibrationDiscProps) {
  const uid = useId().replace(/[^a-zA-Z0-9]/g, "");
  const topArcId = `discTopArc${uid}`;
  const bottomArcId = `discBottomArc${uid}`;
  const prefersReducedMotion = useReducedMotion();
  const [spins, setSpins] = useState(1);
  const [spinning, setSpinning] = useState(!prefersReducedMotion);

  const ticks = Array.from({ length: 24 }, (_, idx) => idx * 15);

  return (
    <motion.div
      className="calibration-disc relative inline-flex select-none items-center justify-center bg-labelOrange text-onLabel"
      style={{ width: size, height: size }}
      initial={prefersReducedMotion ? false : { rotate: 0 }}
      animate={prefersReducedMotion ? { rotate: 0 } : { rotate: spins * 360 }}
      transition={
        prefersReducedMotion
          ? { duration: 0 }
          : { duration: 2.4, ease: [0.22, 1, 0.36, 1] }
      }
      onAnimationComplete={() => setSpinning(false)}
      onMouseEnter={() => {
        if (!prefersReducedMotion && !spinning) {
          setSpinning(true);
          setSpins((prev) => prev + 1);
        }
      }}
      aria-label="R.V AI optical calibration disc"
    >
      <svg
        viewBox="0 0 220 220"
        width={size}
        height={size}
        className="calibration-disc block"
        aria-hidden="true"
      >
        <defs>
          <path
            id={topArcId}
            d="M 28,110 A 82,82 0 1,1 192,110"
            fill="none"
          />
          <path
            id={bottomArcId}
            d="M 24,110 A 86,86 0 0,0 196,110"
            fill="none"
          />
        </defs>

        {ticks.map((deg) => {
          const major = deg % 45 === 0;
          return (
            <line
              key={deg}
              x1="110"
              y1="6"
              x2="110"
              y2={major ? "16" : "11"}
              stroke="#0D0D0D"
              strokeWidth={major ? "2.2" : "1.2"}
              transform={`rotate(${deg} 110 110)`}
            />
          );
        })}

        <text
          fill="#0D0D0D"
          fontFamily="JetBrains Mono, monospace"
          fontSize="14"
          fontWeight="500"
          letterSpacing="2.2"
        >
          <textPath href={`#${topArcId}`} startOffset="50%" textAnchor="middle">
            R.V AI ROAD VISION
          </textPath>
        </text>

        <text
          fill="#0D0D0D"
          fontFamily="JetBrains Mono, monospace"
          fontSize="14"
          fontWeight="500"
          letterSpacing="2.0"
        >
          <textPath href={`#${bottomArcId}`} startOffset="50%" textAnchor="middle">
            YOLOV8 ALANDI PUNE
          </textPath>
        </text>

        <line x1="74" y1="110" x2="90" y2="110" stroke="#0D0D0D" strokeWidth="2" />
        <line x1="130" y1="110" x2="146" y2="110" stroke="#0D0D0D" strokeWidth="2" />
        <line x1="110" y1="74" x2="110" y2="90" stroke="#0D0D0D" strokeWidth="2" />
        <line x1="110" y1="130" x2="110" y2="146" stroke="#0D0D0D" strokeWidth="2" />
      </svg>

      <span
        className="calibration-aperture pointer-events-none absolute bg-onLabel"
        style={{
          width: Math.round(size * 0.145),
          height: Math.round(size * 0.145),
        }}
        aria-hidden="true"
      />
    </motion.div>
  );
}
